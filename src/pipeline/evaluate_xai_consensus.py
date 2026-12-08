import json
import os
import sys
from datetime import datetime, timezone
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.dataset_splits import (
    CALIBRATION_PATH,
    DATASET_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    get_file_sha256,
    load_saved_splits,
    mad_scale,
    set_global_determinism,
    z_score_scale,
)
from src.core.inference import load_calibration_temperature
from src.core.xai import (
    build_logits_model,
    compute_gradcam,
    compute_integrated_gradients,
    compute_shap,
    create_shap_explainer,
    load_train_noise_background,
)
from src.pipeline.evaluate_zscore_vs_mad import run_mc_dropout_batch


def _to_dist(arr):
    a = np.asarray(arr, dtype=np.float64)
    s = np.sum(a)
    return a / s if s > 0 else np.zeros_like(a)


def _shannon_entropy(dist):
    p = dist[dist > 0]
    if len(p) == 0:
        return 1.0
    return float(-np.sum(p * np.log(p)) / np.log(len(dist)))


def _summary_stats(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {
        'mean': float(np.mean(arr)),
        'std': float(np.std(arr)),
        'median': float(np.median(arr)),
        'min': float(np.min(arr)),
        'max': float(np.max(arr)),
        'n': int(len(arr)),
    }


def _safe_corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0, 0.0
    pr, _ = pearsonr(a, b)
    sr, _ = spearmanr(a, b)
    return (
        float(pr) if np.isfinite(pr) else 0.0,
        float(sr) if np.isfinite(sr) else 0.0,
    )


def main():
    set_global_determinism(RANDOM_SEED)

    data = np.load(DATASET_PATH)
    X_raw = data['X']
    y_all = data['y']
    tics_all = np.asarray(data['tic_ids'], dtype=str)

    train_idx, _, test_idx, _ = load_saved_splits(splits_path=SPLITS_PATH, dataset_path=DATASET_PATH)
    X_test_raw = X_raw[test_idx]
    y_test = y_all[test_idx]
    tics_test = tics_all[test_idx]

    X_test_z = z_score_scale(X_test_raw)
    X_test_m = mad_scale(X_test_raw)

    model = load_model(MODEL_PATH)
    temperature = load_calibration_temperature(CALIBRATION_PATH)

    # Build shared pre-softmax logits model & train-only 50-sample Noise background for SHAP
    logits_model = build_logits_model(model)
    train_noise_bg = load_train_noise_background(n_samples=50, seed=RANDOM_SEED)
    shap_explainer = create_shap_explainer(model, background=train_noise_bg)

    # --- 0. VERIFICATION CHECKS (SHAP determinism & logits parity) ---
    sample_x = X_test_z[np.where(y_test == 1)[0][0]:np.where(y_test == 1)[0][0] + 1]
    sh_a = np.asarray(compute_shap(model, sample_x, target_class=1, seed=RANDOM_SEED, explainer=shap_explainer))
    sh_b = np.asarray(compute_shap(model, sample_x, target_class=1, seed=RANDOM_SEED, explainer=shap_explainer))
    shap_repeat_max_diff = float(np.max(np.abs(sh_a - sh_b)))
    assert shap_repeat_max_diff == 0.0, f"SHAP non-deterministic! max_diff={shap_repeat_max_diff}"

    direct_probs = model(tf.convert_to_tensor(sample_x, dtype=tf.float32), training=False).numpy()
    logit_probs = tf.nn.softmax(logits_model(tf.convert_to_tensor(sample_x, dtype=tf.float32), training=False), axis=-1).numpy()
    logits_parity_diff = float(np.max(np.abs(direct_probs - logit_probs)))
    assert logits_parity_diff < 1e-6, f"Logits model mismatch: {logits_parity_diff}"
    print(f"[PASS] SHAP determinism verified (max_diff={shap_repeat_max_diff:.1e}) & logits parity ({logits_parity_diff:.1e}).", flush=True)

    # --- 1. XAI CONSENSUS ON ALL 45 TEST PLANETS ---
    planet_mask = (y_test == 1)
    planet_indices = np.where(planet_mask)[0]
    print(f"Running XAI Consensus (Grad-CAM conv1d, IG m=300, SHAP) across {len(planet_indices)} test Planets...", flush=True)

    methods = ['gradcam_conv1d', 'ig_m300', 'shap']
    energy_900_1100 = {m: [] for m in methods}
    energy_850_1150 = {m: [] for m in methods}
    entropies = {m: [] for m in methods}
    ig_planet_abs_err = []
    ig_planet_rel_err = []

    pairs = [
        ('gradcam_conv1d', 'ig_m300'),
        ('gradcam_conv1d', 'shap'),
        ('ig_m300', 'shap'),
    ]
    pair_pearson = {f"{a}__vs__{b}": [] for a, b in pairs}
    pair_spearman = {f"{a}__vs__{b}": [] for a, b in pairs}
    pair_top20_iou = {f"{a}__vs__{b}": [] for a, b in pairs}

    for count, idx in enumerate(planet_indices, start=1):
        x_z = X_test_z[idx:idx + 1]

        hm_gc = np.asarray(compute_gradcam(model, x_z, 'conv1d', target_class=1), dtype=np.float64)
        ig_det = compute_integrated_gradients(model, x_z, m_steps=300, target_class=1, return_details=True)
        hm_ig = np.asarray(ig_det['heatmap'], dtype=np.float64)
        hm_sh = np.asarray(
            compute_shap(model, x_z, target_class=1, seed=RANDOM_SEED, explainer=shap_explainer),
            dtype=np.float64,
        )

        ig_planet_abs_err.append(ig_det['completeness_error'])
        ig_planet_rel_err.append(ig_det['relative_error'])

        maps = {'gradcam_conv1d': hm_gc, 'ig_m300': hm_ig, 'shap': hm_sh}
        dists = {m: _to_dist(v) for m, v in maps.items()}

        for m, d in dists.items():
            energy_900_1100[m].append(float(np.sum(d[900:1100])))
            energy_850_1150[m].append(float(np.sum(d[850:1150])))
            entropies[m].append(_shannon_entropy(d))

        for a, b in pairs:
            da, db = dists[a], dists[b]
            pr, sr = _safe_corr(da, db)
            key = f"{a}__vs__{b}"
            pair_pearson[key].append(pr)
            pair_spearman[key].append(sr)

            top_a = da >= np.percentile(da, 80)
            top_b = db >= np.percentile(db, 80)
            union = np.sum(top_a | top_b)
            pair_top20_iou[key].append(float(np.sum(top_a & top_b) / union) if union > 0 else 0.0)

        if count % 15 == 0 or count == len(planet_indices):
            print(f"  Planet consensus progress: {count}/{len(planet_indices)}", flush=True)

    # --- 2. EB COLLAPSE DIAGNOSTIC UNDER MAD * 1.4826 ---
    print("Running MC-Dropout classification on test split to isolate Z-correct -> MAD-wrong EBs...", flush=True)
    _, z_cal_probs, _, _ = run_mc_dropout_batch(
        model, X_test_z, temperature=temperature, num_passes=50, seed=RANDOM_SEED
    )
    _, m_cal_probs, _, _ = run_mc_dropout_batch(
        model, X_test_m, temperature=temperature, num_passes=50, seed=RANDOM_SEED
    )
    pred_z = np.argmax(z_cal_probs, axis=1)
    pred_m = np.argmax(m_cal_probs, axis=1)

    eb_indices = np.where(y_test == 2)[0]
    flipped_eb_indices = [int(i) for i in eb_indices if pred_z[i] == 2 and pred_m[i] != 2]
    stable_eb_indices = [int(i) for i in eb_indices if pred_z[i] == 2 and pred_m[i] == 2]
    print(f"Test EBs: total={len(eb_indices)}, Z-correct={sum(pred_z[eb_indices]==2)}, "
          f"flipped (Z=EB -> MAD!=EB)={len(flipped_eb_indices)}, stable (both=EB)={len(stable_eb_indices)}", flush=True)

    def _analyze_eb_group(indices_list):
        z_in_200, m_in_200 = [], []
        z_out_200, m_out_200 = [], []
        z_in_300, m_in_300 = [], []
        z_entropy, m_entropy = [], []
        ig_err_z, ig_err_m = [], []
        ig_rel_z, ig_rel_m = [], []
        per_star = []

        for idx in indices_list:
            xz = X_test_z[idx:idx + 1]
            xm = X_test_m[idx:idx + 1]

            det_z = compute_integrated_gradients(model, xz, m_steps=300, target_class=2, return_details=True)
            det_m = compute_integrated_gradients(model, xm, m_steps=300, target_class=2, return_details=True)

            dz = _to_dist(det_z['heatmap'])
            dm = _to_dist(det_m['heatmap'])

            ez_200 = float(np.sum(dz[900:1100]))
            em_200 = float(np.sum(dm[900:1100]))
            ez_300 = float(np.sum(dz[850:1150]))
            em_300 = float(np.sum(dm[850:1150]))

            z_in_200.append(ez_200)
            m_in_200.append(em_200)
            z_out_200.append(1.0 - ez_200)
            m_out_200.append(1.0 - em_200)
            z_in_300.append(ez_300)
            m_in_300.append(em_300)
            z_entropy.append(_shannon_entropy(dz))
            m_entropy.append(_shannon_entropy(dm))

            ig_err_z.append(det_z['completeness_error'])
            ig_err_m.append(det_m['completeness_error'])
            ig_rel_z.append(det_z['relative_error'])
            ig_rel_m.append(det_m['relative_error'])

            per_star.append({
                'test_local_idx': int(idx),
                'tic_id': str(tics_test[idx]),
                'z_pred_class': int(pred_z[idx]),
                'mad_pred_class': int(pred_m[idx]),
                'z_prob_eb': float(z_cal_probs[idx, 2]),
                'mad_prob_eb': float(m_cal_probs[idx, 2]),
                'z_energy_900_1100': ez_200,
                'mad_energy_900_1100': em_200,
                'delta_energy_900_1100': em_200 - ez_200,
                'z_energy_outside': 1.0 - ez_200,
                'mad_energy_outside': 1.0 - em_200,
            })

        return {
            'count': int(len(indices_list)),
            'z_score': {
                'energy_in_900_1100': _summary_stats(z_in_200),
                'energy_outside_900_1100': _summary_stats(z_out_200),
                'energy_in_850_1150': _summary_stats(z_in_300),
                'normalized_shannon_entropy': _summary_stats(z_entropy),
                'ig_completeness_abs_error': _summary_stats(ig_err_z),
                'ig_completeness_rel_error': _summary_stats(ig_rel_z),
            },
            'mad_14826': {
                'energy_in_900_1100': _summary_stats(m_in_200),
                'energy_outside_900_1100': _summary_stats(m_out_200),
                'energy_in_850_1150': _summary_stats(m_in_300),
                'normalized_shannon_entropy': _summary_stats(m_entropy),
                'ig_completeness_abs_error': _summary_stats(ig_err_m),
                'ig_completeness_rel_error': _summary_stats(ig_rel_m),
            },
            'delta_mad_minus_zscore': {
                'energy_in_900_1100': _summary_stats(np.asarray(m_in_200) - np.asarray(z_in_200)),
                'energy_outside_900_1100': _summary_stats(np.asarray(m_out_200) - np.asarray(z_out_200)),
                'normalized_shannon_entropy': _summary_stats(np.asarray(m_entropy) - np.asarray(z_entropy)),
            },
            'per_target_details': per_star,
        }

    flipped_eb_summary = _analyze_eb_group(flipped_eb_indices)
    stable_eb_summary = _analyze_eb_group(stable_eb_indices)

    all_ig_abs = ig_planet_abs_err + [
        v for g in (flipped_eb_summary, stable_eb_summary)
        for v in (
            [g['z_score']['ig_completeness_abs_error']['max']] if g['count'] > 0 else []
        )
    ]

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
        'methodological_checks': {
            'differentiation_target': 'pre-softmax logits (Grad-CAM, IG, SHAP)',
            'ig_quadrature': 'trapezoidal (m_steps=300, zero baseline)',
            'shap_background': {
                'source': 'train split Noise (class 0) only',
                'n_samples': 50,
                'seed': RANDOM_SEED,
                'rseed': RANDOM_SEED,
            },
            'shap_repeatability_max_diff': shap_repeat_max_diff,
            'logits_model_parity_max_diff': logits_parity_diff,
            'ig_completeness_planet_test_45': {
                'abs_error': _summary_stats(ig_planet_abs_err),
                'rel_error': _summary_stats(ig_planet_rel_err),
            },
        },
        'experiment_1_planet_xai_consensus': {
            'cohort': 'test split Planets (y == 1)',
            'n_targets': int(len(planet_indices)),
            'per_method': {
                m: {
                    'energy_in_900_1100': _summary_stats(energy_900_1100[m]),
                    'energy_in_850_1150': _summary_stats(energy_850_1150[m]),
                    'normalized_shannon_entropy': _summary_stats(entropies[m]),
                }
                for m in methods
            },
            'pairwise_agreement': {
                key: {
                    'pearson_r': _summary_stats(pair_pearson[key]),
                    'spearman_rho': _summary_stats(pair_spearman[key]),
                    'top20pct_iou': _summary_stats(pair_top20_iou[key]),
                }
                for key in pair_pearson
            },
        },
        'experiment_2_eb_mad_collapse_ig_diagnostic': {
            'cohort': 'test split EBs (y == 2), calibrated MC-Dropout T=' + f'{temperature:.4f}',
            'total_test_ebs': int(len(eb_indices)),
            'z_correct_eb_count': int(sum(pred_z[eb_indices] == 2)),
            'mad_correct_eb_count': int(sum(pred_m[eb_indices] == 2)),
            'flipped_z_correct_to_mad_wrong': flipped_eb_summary,
            'stable_both_correct': stable_eb_summary,
        },
    }

    save_path = os.path.join('docs', 'reports', 'xai_consensus_v2.json')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=4)
    print(f"\n[SAVED] XAI consensus & EB collapse report written to {save_path}", flush=True)


if __name__ == '__main__':
    main()
