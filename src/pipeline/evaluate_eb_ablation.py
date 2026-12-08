import json
import os
import sys
from datetime import datetime, timezone
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.dataset_splits import (
    CALIBRATION_PATH,
    DATASET_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    get_file_sha256,
    load_saved_splits,
    set_global_determinism,
    z_score_scale,
)
from src.core.inference import extract_logits, load_calibration_temperature
from src.core.xai import compute_integrated_gradients
from src.pipeline.evaluate_zscore_vs_mad import run_mc_dropout_batch


def _summary_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'median': float(np.median(arr)),
        'iqr_25': float(np.percentile(arr, 25)),
        'iqr_75': float(np.percentile(arr, 75)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'n': int(len(arr)),
    }


def _wilcoxon_paired(a, b):
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return {'statistic': 0.0, 'p_value': 1.0, 'median_diff_a_minus_b': 0.0}
    res = wilcoxon(a, b, alternative='two-sided', zero_method='wilcox')
    return {
        'statistic': float(res.statistic),
        'p_value': float(res.pvalue),
        'median_diff_a_minus_b': float(np.median(diff)),
        'mean_diff_a_minus_b': float(np.mean(diff)),
    }


def _calibrated_probs_batch(model, X_batch, temperature):
    logits = extract_logits(model, tf.convert_to_tensor(X_batch, dtype=tf.float32), training=False)
    return tf.nn.softmax(logits / float(temperature), axis=-1).numpy()


def _apply_mask(x_1d, indices, fill_mode, rng, med, sigma_mad):
    x_masked = x_1d.copy()
    if fill_mode == 'zero':
        x_masked[indices] = 0.0
    elif fill_mode == 'gaussian_mad':
        x_masked[indices] = rng.normal(loc=med, scale=sigma_mad, size=len(indices))
    else:
        raise ValueError(f"Unknown fill_mode: {fill_mode}")
    return x_masked


def main():
    set_global_determinism(RANDOM_SEED)
    rng = np.random.default_rng(RANDOM_SEED)

    data = np.load(DATASET_PATH)
    X_raw = data['X']
    y_all = data['y']
    tics_all = np.asarray(data['tic_ids'], dtype=str)

    _, _, test_idx, _ = load_saved_splits(splits_path=SPLITS_PATH, dataset_path=DATASET_PATH)
    X_test_z = z_score_scale(X_raw[test_idx])
    y_test = y_all[test_idx]
    tics_test = tics_all[test_idx]

    model = load_model(MODEL_PATH)
    temperature = load_calibration_temperature(CALIBRATION_PATH)

    # Identify exact 32 EBs correctly classified under calibrated Z-score MC-Dropout
    _, z_cal_probs, _, _ = run_mc_dropout_batch(
        model, X_test_z, temperature=temperature, num_passes=50, seed=RANDOM_SEED
    )
    pred_mc = np.argmax(z_cal_probs, axis=1)
    eb_indices = np.where((y_test == 2) & (pred_mc == 2))[0]
    assert len(eb_indices) == 32, f"Expected 32 Z-correct EBs, found {len(eb_indices)}"
    print(f"Selected {len(eb_indices)} Z-score-correct test EBs (T={temperature:.4f}).", flush=True)

    X_eb = X_test_z[eb_indices]
    tics_eb = tics_test[eb_indices]

    # Deterministic calibrated baseline probabilities for noise-free counterfactual deltas
    orig_probs = _calibrated_probs_batch(model, X_eb, temperature)
    orig_eb_prob = orig_probs[:, 2]

    central_idx = np.arange(900, 1100)
    outside_pool = np.concatenate([np.arange(0, 900), np.arange(1100, 2000)])
    # Valid contiguous 200-bin window starts strictly disjoint from [900, 1100)
    valid_rand_starts = np.concatenate([np.arange(0, 701), np.arange(1100, 1801)])

    # Precompute Top-200 IG out-of-eclipse bins & out-of-eclipse baseline stats per EB
    top200_ig_indices_list = []
    rand_windows_list = []
    baseline_params = []

    print("Computing IG (m_steps=300, pre-softmax logits) for Top-200 out-of-eclipse bins...", flush=True)
    for i in range(len(X_eb)):
        x_1d = X_eb[i, :, 0]
        out_vals = x_1d[outside_pool]
        med = float(np.median(out_vals))
        mad = float(np.median(np.abs(out_vals - med)))
        sigma_mad = max(mad * 1.4826, 1e-6)
        baseline_params.append((med, sigma_mad))

        hm_ig = np.asarray(
            compute_integrated_gradients(model, X_eb[i:i + 1], m_steps=300, target_class=2),
            dtype=np.float64,
        )
        hm_outside = hm_ig[outside_pool]
        top_local = np.argsort(hm_outside)[-200:]
        top_bins = np.sort(outside_pool[top_local])
        assert len(np.intersect1d(top_bins, central_idx)) == 0
        top200_ig_indices_list.append(top_bins)

        starts = rng.choice(valid_rand_starts, size=5, replace=False)
        windows = [np.arange(int(s), int(s) + 200) for s in starts]
        for w in windows:
            assert len(np.intersect1d(w, central_idx)) == 0
        rand_windows_list.append(windows)

    results_by_fill = {}

    for fill_mode in ['zero', 'gaussian_mad']:
        n_noise_draws = 1 if fill_mode == 'zero' else 5
        cond_data = {
            'central_eclipse_900_1100': {'drops': [], 'new_probs': [], 'flips': [], 'flip_to_planet': [], 'flip_to_noise': []},
            'random_out_of_eclipse_200': {'drops': [], 'new_probs': [], 'flips': [], 'flip_to_planet': [], 'flip_to_noise': []},
            'top200_ig_out_of_eclipse': {'drops': [], 'new_probs': [], 'flips': [], 'flip_to_planet': [], 'flip_to_noise': []},
        }

        for i in range(len(X_eb)):
            x_1d = X_eb[i, :, 0]
            med, sigma_mad = baseline_params[i]
            p0 = float(orig_eb_prob[i])

            # 1. Central [900, 1100]
            masked_batch = np.array([
                _apply_mask(x_1d, central_idx, fill_mode, rng, med, sigma_mad).reshape(2000, 1)
                for _ in range(n_noise_draws)
            ])
            probs = _calibrated_probs_batch(model, masked_batch, temperature)
            mean_p_eb = float(np.mean(probs[:, 2]))
            mean_probs = np.mean(probs, axis=0)
            pred_cls = int(np.argmax(mean_probs))
            cond_data['central_eclipse_900_1100']['new_probs'].append(mean_p_eb)
            cond_data['central_eclipse_900_1100']['drops'].append(p0 - mean_p_eb)
            cond_data['central_eclipse_900_1100']['flips'].append(1.0 if pred_cls != 2 else 0.0)
            cond_data['central_eclipse_900_1100']['flip_to_planet'].append(1.0 if pred_cls == 1 else 0.0)
            cond_data['central_eclipse_900_1100']['flip_to_noise'].append(1.0 if pred_cls == 0 else 0.0)

            # 2. Random 200-bin out-of-eclipse (5 draws)
            rand_masked = []
            for w in rand_windows_list[i]:
                for _ in range(n_noise_draws):
                    rand_masked.append(_apply_mask(x_1d, w, fill_mode, rng, med, sigma_mad).reshape(2000, 1))
            r_probs = _calibrated_probs_batch(model, np.array(rand_masked), temperature)
            # Average per random window first, then over 5 windows
            r_probs_reshaped = r_probs.reshape(5, n_noise_draws, 3).mean(axis=1)
            r_p_eb_mean = float(np.mean(r_probs_reshaped[:, 2]))
            r_flip_rate = float(np.mean(np.argmax(r_probs_reshaped, axis=1) != 2))
            r_flip_planet = float(np.mean(np.argmax(r_probs_reshaped, axis=1) == 1))
            r_flip_noise = float(np.mean(np.argmax(r_probs_reshaped, axis=1) == 0))
            cond_data['random_out_of_eclipse_200']['new_probs'].append(r_p_eb_mean)
            cond_data['random_out_of_eclipse_200']['drops'].append(p0 - r_p_eb_mean)
            cond_data['random_out_of_eclipse_200']['flips'].append(r_flip_rate)
            cond_data['random_out_of_eclipse_200']['flip_to_planet'].append(r_flip_planet)
            cond_data['random_out_of_eclipse_200']['flip_to_noise'].append(r_flip_noise)

            # 3. Top-200 IG out-of-eclipse
            top_bins = top200_ig_indices_list[i]
            top_batch = np.array([
                _apply_mask(x_1d, top_bins, fill_mode, rng, med, sigma_mad).reshape(2000, 1)
                for _ in range(n_noise_draws)
            ])
            t_probs = _calibrated_probs_batch(model, top_batch, temperature)
            t_p_eb = float(np.mean(t_probs[:, 2]))
            t_mean_probs = np.mean(t_probs, axis=0)
            t_cls = int(np.argmax(t_mean_probs))
            cond_data['top200_ig_out_of_eclipse']['new_probs'].append(t_p_eb)
            cond_data['top200_ig_out_of_eclipse']['drops'].append(p0 - t_p_eb)
            cond_data['top200_ig_out_of_eclipse']['flips'].append(1.0 if t_cls != 2 else 0.0)
            cond_data['top200_ig_out_of_eclipse']['flip_to_planet'].append(1.0 if t_cls == 1 else 0.0)
            cond_data['top200_ig_out_of_eclipse']['flip_to_noise'].append(1.0 if t_cls == 0 else 0.0)

        summary_conditions = {}
        for cname, cvals in cond_data.items():
            summary_conditions[cname] = {
                'eb_prob_drop': _summary_stats(cvals['drops']),
                'masked_eb_prob': _summary_stats(cvals['new_probs']),
                'flip_out_of_eb_rate': float(np.mean(cvals['flips'])),
                'flip_to_planet_rate': float(np.mean(cvals['flip_to_planet'])),
                'flip_to_noise_rate': float(np.mean(cvals['flip_to_noise'])),
            }

        wilcoxon_central_vs_top_ig = _wilcoxon_paired(
            cond_data['central_eclipse_900_1100']['drops'],
            cond_data['top200_ig_out_of_eclipse']['drops'],
        )
        wilcoxon_top_ig_vs_random = _wilcoxon_paired(
            cond_data['top200_ig_out_of_eclipse']['drops'],
            cond_data['random_out_of_eclipse_200']['drops'],
        )

        results_by_fill[fill_mode] = {
            'n_noise_realizations_per_mask': n_noise_draws,
            'conditions': summary_conditions,
            'wilcoxon_central_vs_top200_ig_out_of_eclipse': wilcoxon_central_vs_top_ig,
            'wilcoxon_top200_ig_vs_random_out_of_eclipse': wilcoxon_top_ig_vs_random,
        }

    report = {
        'report_version': '2.0.0',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'random_seed': RANDOM_SEED,
        'artifacts': {
            'dataset_path': DATASET_PATH.replace('\\', '/'),
            'dataset_sha256': get_file_sha256(DATASET_PATH),
            'model_path': MODEL_PATH.replace('\\', '/'),
            'model_sha256': get_file_sha256(MODEL_PATH),
            'splits_path': SPLITS_PATH.replace('\\', '/'),
            'splits_sha256': get_file_sha256(SPLITS_PATH),
            'temperature': float(temperature),
        },
        'cohort': {
            'description': 'Z-score MC-Dropout correctly classified EBs (y == 2) in test split',
            'n_ebs': int(len(eb_indices)),
            'tic_ids': tics_eb.tolist(),
            'baseline_deterministic_eb_prob': _summary_stats(orig_eb_prob),
            'baseline_deterministic_eb_accuracy': float(np.mean(np.argmax(orig_probs, axis=1) == 2)),
        },
        'fill_modes': results_by_fill,
    }

    save_path = os.path.join('docs', 'reports', 'eb_ablation_v2.json')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=4)

    print("\n=== SYSTEMATIC CAUSAL EB ABLATION (N=32 Test EBs) ===")
    for fm, fdata in results_by_fill.items():
        print(f"\nFill Mode: {fm}")
        for cname, cs in fdata['conditions'].items():
            d = cs['eb_prob_drop']
            print(
                f"  {cname:28s} | Drop mean={d['mean']:+.4f} (med={d['median']:+.4f}) | "
                f"Flip={cs['flip_out_of_eb_rate']*100:.1f}% (Planet={cs['flip_to_planet_rate']*100:.1f}%, Noise={cs['flip_to_noise_rate']*100:.1f}%)"
            )
        w1 = fdata['wilcoxon_central_vs_top200_ig_out_of_eclipse']
        w2 = fdata['wilcoxon_top200_ig_vs_random_out_of_eclipse']
        print(f"  Wilcoxon Central vs Top200-IG-Out: stat={w1['statistic']:.1f}, p={w1['p_value']:.4e}")
        print(f"  Wilcoxon Top200-IG-Out vs Random:  stat={w2['statistic']:.1f}, p={w2['p_value']:.4e}")
    print(f"\n[SAVED] {save_path}")


if __name__ == '__main__':
    main()
