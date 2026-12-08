import json
import os
import sys
from datetime import datetime, timezone
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from scipy.stats import binomtest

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
from src.core.inference import extract_logits, load_calibration_temperature
from src.pipeline.calibrate_model import calculate_ece


CLASS_NAMES = ['Noise (0)', 'Planet (1)', 'EB (2)']


def multiclass_brier_score(y_true, y_prob, n_classes=3):
    """Exact multiclass Brier Score per EVALUATION_METRICS_MATH.md: (1/N) * sum_n sum_k (f_nk - o_nk)^2."""
    y_onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((y_prob - y_onehot) ** 2, axis=1)))


def run_mc_dropout_batch(model, X, temperature=1.0, num_passes=50, seed=RANDOM_SEED):
    """
    Execute num_passes MC-Dropout forward passes on true pre-softmax logits.
    Returns:
      raw_mean_probs: (N, 3) mean uncalibrated probabilities
      cal_mean_probs: (N, 3) mean temperature-scaled probabilities
      mc_std_per_sample: (N,) mean per-class standard deviation (np.std) on calibrated probabilities
      raw_mc_std_per_sample: (N,) mean per-class standard deviation (np.std) on uncalibrated probabilities
    """
    set_global_determinism(seed)
    X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)

    raw_passes = []
    cal_passes = []
    for _ in range(num_passes):
        logits = extract_logits(model, X_tensor, training=True)
        raw_p = tf.nn.softmax(logits, axis=-1).numpy()
        cal_p = tf.nn.softmax(logits / float(temperature), axis=-1).numpy()
        raw_passes.append(raw_p)
        cal_passes.append(cal_p)

    raw_passes = np.asarray(raw_passes, dtype=np.float64)
    cal_passes = np.asarray(cal_passes, dtype=np.float64)

    raw_mean = np.mean(raw_passes, axis=0)
    cal_mean = np.mean(cal_passes, axis=0)

    raw_mc_std = np.mean(np.std(raw_passes, axis=0), axis=1)
    cal_mc_std = np.mean(np.std(cal_passes, axis=0), axis=1)

    return raw_mean, cal_mean, cal_mc_std, raw_mc_std


def mcnemar_test(y_true, pred_a, pred_b):
    """Paired McNemar's test comparing two classifiers on identical test targets."""
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    n01 = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    n00 = int(np.sum(~correct_a & ~correct_b))

    discordant = n10 + n01
    if discordant == 0:
        chi2_cc = 0.0
        p_exact = 1.0
    else:
        chi2_cc = float(((abs(n10 - n01) - 1.0) ** 2) / discordant)
        p_exact = float(binomtest(min(n10, n01), n=discordant, p=0.5, alternative='two-sided').pvalue)

    return {
        'n11_both_correct': n11,
        'n10_zscore_only_correct': n10,
        'n01_mad_only_correct': n01,
        'n00_both_wrong': n00,
        'discordant_pairs': int(discordant),
        'chi2_continuity_corrected': chi2_cc,
        'exact_binomial_p_value': p_exact,
    }


def cluster_bootstrap_cis(
    y_true,
    tic_ids_test,
    probs_z,
    std_z,
    probs_m,
    std_m,
    n_bootstrap=2000,
    seed=RANDOM_SEED,
):
    """
    Cluster bootstrap grouped by TIC ID (preserving Planet+Noise pairing within stars)
    for 95% confidence intervals on individual metrics and paired deltas (MAD - Z-score).
    """
    rng = np.random.default_rng(seed)
    unique_tics = np.unique(tic_ids_test)
    tic_to_idx = {t: np.where(tic_ids_test == t)[0] for t in unique_tics}
    n_clusters = len(unique_tics)

    metrics_keys = [
        'z_acc', 'm_acc', 'delta_acc',
        'z_auc', 'm_auc', 'delta_auc',
        'z_planet_f1', 'm_planet_f1', 'delta_planet_f1',
        'z_brier', 'm_brier', 'delta_brier',
        'z_ece', 'm_ece', 'delta_ece',
        'z_mc_std', 'm_mc_std', 'delta_mc_std',
    ]
    samples = {k: [] for k in metrics_keys}

    for _ in range(n_bootstrap):
        drawn_tics = rng.choice(unique_tics, size=n_clusters, replace=True)
        idx = np.concatenate([tic_to_idx[t] for t in drawn_tics])
        yb = y_true[idx]
        if len(np.unique(yb)) < 3:
            continue

        pzb, pmb = probs_z[idx], probs_m[idx]
        szb, smb = std_z[idx], std_m[idx]
        pred_zb = np.argmax(pzb, axis=1)
        pred_mb = np.argmax(pmb, axis=1)

        acc_z = float(accuracy_score(yb, pred_zb))
        acc_m = float(accuracy_score(yb, pred_mb))

        yb_oh = np.eye(3)[yb]
        auc_z = float(roc_auc_score(yb_oh, pzb, multi_class='ovr', average='weighted'))
        auc_m = float(roc_auc_score(yb_oh, pmb, multi_class='ovr', average='weighted'))

        f1_z = float(f1_score(yb, pred_zb, labels=[0, 1, 2], average=None)[1])
        f1_m = float(f1_score(yb, pred_mb, labels=[0, 1, 2], average=None)[1])

        brier_z = multiclass_brier_score(yb, pzb)
        brier_m = multiclass_brier_score(yb, pmb)

        ece_z, _ = calculate_ece(yb, pzb)
        ece_m, _ = calculate_ece(yb, pmb)

        std_mean_z = float(np.mean(szb))
        std_mean_m = float(np.mean(smb))

        samples['z_acc'].append(acc_z)
        samples['m_acc'].append(acc_m)
        samples['delta_acc'].append(acc_m - acc_z)

        samples['z_auc'].append(auc_z)
        samples['m_auc'].append(auc_m)
        samples['delta_auc'].append(auc_m - auc_z)

        samples['z_planet_f1'].append(f1_z)
        samples['m_planet_f1'].append(f1_m)
        samples['delta_planet_f1'].append(f1_m - f1_z)

        samples['z_brier'].append(brier_z)
        samples['m_brier'].append(brier_m)
        samples['delta_brier'].append(brier_m - brier_z)

        samples['z_ece'].append(ece_z)
        samples['m_ece'].append(ece_m)
        samples['delta_ece'].append(ece_m - ece_z)

        samples['z_mc_std'].append(std_mean_z)
        samples['m_mc_std'].append(std_mean_m)
        samples['delta_mc_std'].append(std_mean_m - std_mean_z)

    cis = {}
    for k, vals in samples.items():
        arr = np.asarray(vals, dtype=np.float64)
        cis[k] = {
            'ci95_low': float(np.percentile(arr, 2.5)),
            'ci95_high': float(np.percentile(arr, 97.5)),
            'n_valid_bootstraps': int(len(arr)),
        }
    return cis


def summarize_condition(y_true, probs, mc_std):
    y_pred = np.argmax(probs, axis=1)
    y_onehot = np.eye(3)[y_true]
    ece, _ = calculate_ece(y_true, probs, n_bins=10)
    brier = multiclass_brier_score(y_true, probs)
    acc = float(accuracy_score(y_true, y_pred))
    roc_weighted = float(roc_auc_score(y_onehot, probs, multi_class='ovr', average='weighted'))
    roc_macro = float(roc_auc_score(y_onehot, probs, multi_class='ovr', average='macro'))
    clf_rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()

    correct_mask = (y_true == y_pred)
    incorrect_mask = ~correct_mask

    return {
        'accuracy': acc,
        'roc_auc_weighted_ovr': roc_weighted,
        'roc_auc_macro_ovr': roc_macro,
        'multiclass_brier_score': brier,
        'expected_calibration_error': ece,
        'mc_dropout_std_mean': float(np.mean(mc_std)),
        'mc_dropout_std_median': float(np.median(mc_std)),
        'mc_dropout_std_correct': float(np.mean(mc_std[correct_mask])) if np.any(correct_mask) else 0.0,
        'mc_dropout_std_incorrect': float(np.mean(mc_std[incorrect_mask])) if np.any(incorrect_mask) else 0.0,
        'classification_report': clf_rep,
        'confusion_matrix': cm,
    }


def main():
    set_global_determinism(RANDOM_SEED)

    data = np.load(DATASET_PATH)
    X_raw = data['X']
    y_all = data['y']
    tics_all = np.asarray(data['tic_ids'], dtype=str)

    _, _, test_idx, split_manifest = load_saved_splits(
        splits_path=SPLITS_PATH, dataset_path=DATASET_PATH
    )
    X_test_raw = X_raw[test_idx]
    y_test = y_all[test_idx]
    tics_test = tics_all[test_idx]

    X_test_z = z_score_scale(X_test_raw)
    X_test_m = mad_scale(X_test_raw)  # Uses MAD * 1.4826

    model = load_model(MODEL_PATH)
    temperature = load_calibration_temperature(CALIBRATION_PATH)

    print(f"Evaluating on ISOLATED TEST SPLIT: {len(y_test)} samples, "
          f"{len(np.unique(tics_test))} unique TICs | Temperature T={temperature:.4f}")

    z_raw_probs, z_cal_probs, z_cal_std, z_raw_std = run_mc_dropout_batch(
        model, X_test_z, temperature=temperature, num_passes=50, seed=RANDOM_SEED
    )
    m_raw_probs, m_cal_probs, m_cal_std, m_raw_std = run_mc_dropout_batch(
        model, X_test_m, temperature=temperature, num_passes=50, seed=RANDOM_SEED
    )

    res_z_raw = summarize_condition(y_test, z_raw_probs, z_raw_std)
    res_z_cal = summarize_condition(y_test, z_cal_probs, z_cal_std)
    res_m_raw = summarize_condition(y_test, m_raw_probs, m_raw_std)
    res_m_cal = summarize_condition(y_test, m_cal_probs, m_cal_std)

    mcnemar = mcnemar_test(y_test, np.argmax(z_cal_probs, axis=1), np.argmax(m_cal_probs, axis=1))
    bootstrap_cis = cluster_bootstrap_cis(
        y_test, tics_test, z_cal_probs, z_cal_std, m_cal_probs, m_cal_std,
        n_bootstrap=2000, seed=RANDOM_SEED
    )

    report = {
        'report_version': '2.0.0',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'random_seed': RANDOM_SEED,
        'artifacts': {
            'dataset_path': DATASET_PATH.replace('\\', '/'),
            'dataset_sha256': get_file_sha256(DATASET_PATH),
            'model_path': MODEL_PATH.replace('\\', '/'),
            'model_sha256': get_file_sha256(MODEL_PATH),
            'calibration_path': CALIBRATION_PATH.replace('\\', '/'),
            'calibration_sha256': get_file_sha256(CALIBRATION_PATH) if os.path.exists(CALIBRATION_PATH) else None,
            'temperature': float(temperature),
        },
        'test_split': {
            'split_name': 'test',
            'n_samples': int(len(y_test)),
            'n_unique_tics': int(len(np.unique(tics_test))),
            'class_counts': split_manifest['splits']['test']['class_counts'],
        },
        'metric_definitions': {
            'mad_scaling': '(x - median(x)) / (MAD(x) * 1.4826)',
            'multiclass_brier_score': '(1/N) * sum_n sum_k (f_nk - o_nk)^2',
            'ece_bins': 10,
            'mc_dropout_passes': 50,
            'mc_dropout_uncertainty': 'mean over classes of np.std across 50 MC-Dropout passes',
            'bootstrap_method': 'Cluster bootstrap over unique TIC IDs (n=2000)',
        },
        'results': {
            'z_score_uncalibrated': res_z_raw,
            'z_score_calibrated': res_z_cal,
            'mad_14826_uncalibrated': res_m_raw,
            'mad_14826_calibrated': res_m_cal,
        },
        'statistical_comparison_calibrated': {
            'mcnemar_test': mcnemar,
            'cluster_bootstrap_95_ci': bootstrap_cis,
            'deltas_mad_minus_zscore': {
                'accuracy': res_m_cal['accuracy'] - res_z_cal['accuracy'],
                'roc_auc_weighted_ovr': res_m_cal['roc_auc_weighted_ovr'] - res_z_cal['roc_auc_weighted_ovr'],
                'planet_f1': (
                    res_m_cal['classification_report']['Planet (1)']['f1-score']
                    - res_z_cal['classification_report']['Planet (1)']['f1-score']
                ),
                'multiclass_brier_score': res_m_cal['multiclass_brier_score'] - res_z_cal['multiclass_brier_score'],
                'expected_calibration_error': (
                    res_m_cal['expected_calibration_error'] - res_z_cal['expected_calibration_error']
                ),
                'mc_dropout_std_mean': res_m_cal['mc_dropout_std_mean'] - res_z_cal['mc_dropout_std_mean'],
            },
        },
    }

    save_path = os.path.join('docs', 'reports', 'zscore_vs_mad_v2_evaluation.json')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(report, f, indent=4)

    print("\n=== UNIFIED TEST EVALUATION (Z-Score vs MAD * 1.4826) ===")
    for label, res in [('Z-Score (Cal)', res_z_cal), ('MAD*1.4826 (Cal)', res_m_cal)]:
        print(
            f"{label:18s} | Acc={res['accuracy']:.4f} | AUC={res['roc_auc_weighted_ovr']:.4f} | "
            f"Planet F1={res['classification_report']['Planet (1)']['f1-score']:.4f} | "
            f"Brier={res['multiclass_brier_score']:.4f} | ECE={res['expected_calibration_error']:.4f} | "
            f"MC-Std={res['mc_dropout_std_mean']:.5f}"
        )
    print(f"McNemar exact p-value: {mcnemar['exact_binomial_p_value']:.4f} "
          f"(n10={mcnemar['n10_zscore_only_correct']}, n01={mcnemar['n01_mad_only_correct']})")
    print(f"Saved JSON report to {save_path}")


if __name__ == '__main__':
    main()
