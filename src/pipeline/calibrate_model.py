import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model
from scipy.optimize import minimize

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
from src.core.inference import extract_logits


def calculate_ece(y_true, y_prob, n_bins=10):
    """
    Calculates Expected Calibration Error (ECE) per EVALUATION_METRICS_MATH.md.
    y_true: Array of true class indices (N,)
    y_prob: Array of predicted probabilities (N, K)
    """
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []

    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = float(np.mean(in_bin))

        if prop_in_bin > 0:
            accuracy_in_bin = float(np.mean(accuracies[in_bin]))
            avg_confidence_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            bin_stats.append({
                'bin_center': float((bin_lower + bin_upper) / 2.0),
                'accuracy': accuracy_in_bin,
                'confidence': avg_confidence_in_bin,
                'count': int(np.sum(in_bin))
            })

    return float(ece), bin_stats


def softmax_np(z):
    e_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e_z / np.sum(e_z, axis=1, keepdims=True)


def compute_nll(probs, labels):
    probs_clipped = np.clip(probs, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(np.log(probs_clipped[np.arange(len(labels)), labels])))


def plot_reliability_diagram(
    val_uncal_stats,
    val_cal_stats,
    val_ece_uncal,
    val_ece_cal,
    test_uncal_stats,
    test_cal_stats,
    test_ece_uncal,
    test_ece_cal,
    optimal_T,
    save_paths,
):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    panels = [
        (axes[0, 0], val_uncal_stats, f"Val-Cal Split (N=135) — Uncalibrated\nECE = {val_ece_uncal * 100:.2f}%", '#ff3366'),
        (axes[0, 1], val_cal_stats, f"Val-Cal Split (N=135) — Calibrated (T = {optimal_T:.4f})\nECE = {val_ece_cal * 100:.2f}%", '#00ffcc'),
        (axes[1, 0], test_uncal_stats, f"Test Split Isolated (N=135, MC-50) — Uncalibrated\nECE = {test_ece_uncal * 100:.2f}%", '#ff3366'),
        (axes[1, 1], test_cal_stats, f"Test Split Isolated (N=135, MC-50) — Calibrated (T = {optimal_T:.4f})\nECE = {test_ece_cal * 100:.2f}%", '#00ffcc'),
    ]

    for ax, stats, title, bar_color in panels:
        confidences = [b['bin_center'] for b in stats]
        accuracies = [b['accuracy'] for b in stats]

        ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')
        ax.bar(
            confidences, accuracies, width=0.09, align='center', alpha=0.75,
            color=bar_color, edgecolor='black'
        )
        ax.plot(confidences, accuracies, marker='o', color='white', linewidth=1.5)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Mean Predicted Confidence')
        ax.set_ylabel('True Accuracy')
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.2)
        ax.set_facecolor('#1e293b')
        ax.legend(loc='upper left')

    fig.suptitle(
        'Reliability Diagrams: Temperature Scaling Fit (Val-Cal) & Held-Out Evaluation (Test)',
        color='white', fontsize=13, fontweight='bold'
    )
    fig.patch.set_facecolor('#0f172a')
    for ax in axes.flat:
        ax.tick_params(colors='white')
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.title.set_color('white')
        for spine in ax.spines.values():
            spine.set_edgecolor('gray')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    for path in save_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.savefig(path, dpi=300, facecolor=fig.get_facecolor())
    plt.close()


def main():
    from src.pipeline.evaluate_zscore_vs_mad import run_mc_dropout_batch

    set_global_determinism(RANDOM_SEED)

    data = np.load(DATASET_PATH)
    X = z_score_scale(data['X'])
    Y = data['y']

    _, val_cal_idx, test_idx, split_manifest = load_saved_splits(
        splits_path=SPLITS_PATH, dataset_path=DATASET_PATH
    )
    X_cal = X[val_cal_idx]
    y_cal = Y[val_cal_idx]
    X_test = X[test_idx]
    y_test = Y[test_idx]
    print(f"Calibrating Temperature exclusively on val_cal split: {len(y_cal)} samples "
          f"({split_manifest['splits']['val_cal']['n_unique_tics']} unique TICs)")

    model = load_model(MODEL_PATH)
    x_tensor = tf.convert_to_tensor(X_cal, dtype=tf.float32)
    logits = extract_logits(model, x_tensor, training=False).numpy()

    y_prob_uncalibrated = softmax_np(logits)
    ece_uncalibrated, stats_uncalibrated = calculate_ece(y_cal, y_prob_uncalibrated)
    nll_uncalibrated = compute_nll(y_prob_uncalibrated, y_cal)
    print(f"Val-Cal Uncalibrated ECE: {ece_uncalibrated * 100:.2f}% | NLL: {nll_uncalibrated:.4f}")

    def nll_objective(T):
        temp = T[0]
        if temp <= 0:
            return 1e9
        return compute_nll(softmax_np(logits / temp), y_cal)

    print("Optimizing Temperature (T) on val_cal logits...")
    res = minimize(nll_objective, x0=[1.0], bounds=[(0.1, 10.0)])
    optimal_T = float(res.x[0])

    y_prob_calibrated = softmax_np(logits / optimal_T)
    ece_calibrated, stats_calibrated = calculate_ece(y_cal, y_prob_calibrated)
    nll_calibrated = compute_nll(y_prob_calibrated, y_cal)
    print(f"Optimal Temperature (T): {optimal_T:.4f}")
    print(f"Val-Cal Calibrated ECE: {ece_calibrated * 100:.2f}% | NLL: {nll_calibrated:.4f}")

    # Evaluate frozen T on held-out test split (same MC-50 protocol as evaluate_zscore_vs_mad.py)
    test_raw_probs, test_cal_probs, _, _ = run_mc_dropout_batch(
        model, X_test, temperature=optimal_T, num_passes=50, seed=RANDOM_SEED
    )
    test_ece_uncal, test_stats_uncal = calculate_ece(y_test, test_raw_probs)
    test_ece_cal, test_stats_cal = calculate_ece(y_test, test_cal_probs)
    print(f"Test Split (MC-50) Uncalibrated ECE: {test_ece_uncal * 100:.2f}% -> Calibrated ECE: {test_ece_cal * 100:.2f}%")

    calibration_data = {
        'temperature': optimal_T,
        'calibration_split': 'val_cal',
        'n_samples': int(len(y_cal)),
        'n_unique_tics': int(split_manifest['splits']['val_cal']['n_unique_tics']),
        'uncalibrated_ece': float(ece_uncalibrated),
        'calibrated_ece': float(ece_calibrated),
        'uncalibrated_nll': float(nll_uncalibrated),
        'calibrated_nll': float(nll_calibrated),
        'model_sha256': get_file_sha256(MODEL_PATH),
        'dataset_sha256': get_file_sha256(DATASET_PATH),
    }

    os.makedirs(os.path.dirname(CALIBRATION_PATH), exist_ok=True)
    with open(CALIBRATION_PATH, 'w') as f:
        json.dump(calibration_data, f, indent=4)
    print(f"Saved calibration parameters to {CALIBRATION_PATH}")

    plot_paths = [
        os.path.join('assets', 'reliability_diagram_ternary.png'),
        os.path.join('static', 'reliability_diagram_ternary.png'),
    ]
    plot_reliability_diagram(
        stats_uncalibrated,
        stats_calibrated,
        ece_uncalibrated,
        ece_calibrated,
        test_stats_uncal,
        test_stats_cal,
        test_ece_uncal,
        test_ece_cal,
        optimal_T,
        plot_paths,
    )
    print(f"Reliability Diagram saved to {plot_paths}")


if __name__ == "__main__":
    main()
