import json
import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.dataset_splits import (
    CALIBRATION_PATH,
    DATASET_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    load_saved_splits,
    mad_scale,
    set_global_determinism,
    z_score_scale,
)
from src.core.inference import load_calibration_temperature
from src.core.xai import compute_gradcam
from src.pipeline.evaluate_zscore_vs_mad import run_mc_dropout_batch


def normalized_shannon_entropy(energy_map):
    """Normalized spatial entropy in [0, 1] of a non-negative 1D attribution distribution."""
    arr = np.asarray(energy_map, dtype=np.float64)
    total = np.sum(arr)
    if total <= 0:
        return 1.0
    p = arr / total
    p = p[p > 0]
    entropy = -np.sum(p * np.log(p))
    return float(entropy / np.log(len(arr)))


def summarize_gradcam_for_layer(model, X_planets_z, X_planets_m, layer_name):
    """Compute quantitative Grad-CAM localization and entropy across all test Planet targets."""
    z_in_200, m_in_200 = [], []
    z_in_300, m_in_300 = [], []
    z_entropies, m_entropies = [], []
    corrs, mses = [], []
    per_target_z_focus = []

    for i in range(len(X_planets_z)):
        hm_z = np.asarray(compute_gradcam(model, X_planets_z[i:i + 1], layer_name, target_class=1), dtype=np.float64)
        hm_m = np.asarray(compute_gradcam(model, X_planets_m[i:i + 1], layer_name, target_class=1), dtype=np.float64)

        sum_z = np.sum(hm_z)
        sum_m = np.sum(hm_m)
        if sum_z <= 0 or sum_m <= 0:
            continue

        dist_z = hm_z / sum_z
        dist_m = hm_m / sum_m

        focus_z_200 = float(np.sum(dist_z[900:1100]))
        focus_m_200 = float(np.sum(dist_m[900:1100]))
        z_in_200.append(focus_z_200)
        m_in_200.append(focus_m_200)
        z_in_300.append(float(np.sum(dist_z[850:1150])))
        m_in_300.append(float(np.sum(dist_m[850:1150])))

        z_entropies.append(normalized_shannon_entropy(dist_z))
        m_entropies.append(normalized_shannon_entropy(dist_m))

        r, _ = pearsonr(dist_z, dist_m)
        corrs.append(float(r) if np.isfinite(r) else 0.0)
        mses.append(float(np.mean((dist_z - dist_m) ** 2)))
        per_target_z_focus.append((i, focus_z_200))

    def _stats(vals):
        arr = np.asarray(vals, dtype=np.float64)
        return {
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'median': float(np.median(arr)),
            'n': int(len(arr)),
        }

    return {
        'layer_name': layer_name,
        'z_score': {
            'energy_in_transit_900_1100': _stats(z_in_200),
            'energy_in_transit_850_1150': _stats(z_in_300),
            'normalized_shannon_entropy': _stats(z_entropies),
        },
        'mad_14826': {
            'energy_in_transit_900_1100': _stats(m_in_200),
            'energy_in_transit_850_1150': _stats(m_in_300),
            'normalized_shannon_entropy': _stats(m_entropies),
        },
        'paired_comparison': {
            'pearson_r': _stats(corrs),
            'distribution_mse': _stats(mses),
        },
        'per_target_z_focus': per_target_z_focus,
    }


def generate_assets():
    set_global_determinism(RANDOM_SEED)
    os.makedirs('docs/assets', exist_ok=True)
    os.makedirs('docs/reports', exist_ok=True)

    print("Loading ternary dataset, frozen test split, and model...")
    data = np.load(DATASET_PATH)
    X_raw = data['X']
    y_all = data['y']
    tics_all = np.asarray(data['tic_ids'], dtype=str)

    _, _, test_idx, _ = load_saved_splits(splits_path=SPLITS_PATH, dataset_path=DATASET_PATH)
    X_test_raw = X_raw[test_idx]
    y_test = y_all[test_idx]
    tics_test = tics_all[test_idx]

    X_test_z = z_score_scale(X_test_raw)
    X_test_m = mad_scale(X_test_raw)

    model = load_model(MODEL_PATH)
    temperature = load_calibration_temperature(CALIBRATION_PATH)

    # --- ASSET 1 & QUANTITATIVE GRAD-CAM ON ALL TEST PLANETS ---
    planet_mask = (y_test == 1)
    planet_test_indices = np.where(planet_mask)[0]
    X_planets_z = X_test_z[planet_mask]
    X_planets_m = X_test_m[planet_mask]
    planet_tics = tics_test[planet_mask]

    print(f"Computing quantitative Grad-CAM across all {len(X_planets_z)} Planet targets in test split...")
    layer_summaries = {}
    for layer_name in ['conv1d', 'conv1d_2']:
        layer_summaries[layer_name] = summarize_gradcam_for_layer(
            model, X_planets_z, X_planets_m, layer_name
        )

    # Pick median-focus test planet on conv1d_2 for a representative non-cherry-picked plot
    focus_list = sorted(layer_summaries['conv1d_2']['per_target_z_focus'], key=lambda t: t[1])
    rep_local_idx = focus_list[len(focus_list) // 2][0] if focus_list else 0
    rep_tic = str(planet_tics[rep_local_idx])

    heatmap_zscore = np.asarray(
        compute_gradcam(model, X_planets_z[rep_local_idx:rep_local_idx + 1], 'conv1d_2', target_class=1)
    )
    heatmap_mad = np.asarray(
        compute_gradcam(model, X_planets_m[rep_local_idx:rep_local_idx + 1], 'conv1d_2', target_class=1)
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    axes[0].plot(X_planets_z[rep_local_idx, :, 0], color='black', alpha=0.7)
    axes[0].imshow(
        np.tile(heatmap_zscore, (10, 1)),
        aspect='auto',
        cmap='jet',
        alpha=0.3,
        extent=[0, 2000, np.min(X_planets_z[rep_local_idx]), np.max(X_planets_z[rep_local_idx])],
    )
    axes[0].set_title(f'Frozen Model on Z-Score Input (Test Planet {rep_tic}, conv1d_2)')
    axes[0].set_ylabel('Flux (Z-Score)')

    axes[1].plot(X_planets_m[rep_local_idx, :, 0], color='black', alpha=0.7)
    axes[1].imshow(
        np.tile(heatmap_mad, (10, 1)),
        aspect='auto',
        cmap='jet',
        alpha=0.3,
        extent=[0, 2000, np.min(X_planets_m[rep_local_idx]), np.max(X_planets_m[rep_local_idx])],
    )
    axes[1].set_title(f'Frozen Model on MAD * 1.4826 Input (Test Planet {rep_tic}, conv1d_2)')
    axes[1].set_ylabel('Flux (MAD * 1.4826)')
    axes[1].set_xlabel('Phase Bins')

    plt.tight_layout()
    plt.savefig('docs/assets/mad_gradcam_comparison.png', dpi=300)
    plt.close()

    # Strip per_target list before saving summary JSON
    gradcam_report = {
        'test_planet_count': int(len(X_planets_z)),
        'representative_plot_tic': rep_tic,
        'layers': {
            lname: {k: v for k, v in summary.items() if k != 'per_target_z_focus'}
            for lname, summary in layer_summaries.items()
        },
    }
    gradcam_json_path = os.path.join('docs', 'reports', 'gradcam_zscore_vs_mad_v2.json')
    with open(gradcam_json_path, 'w') as f:
        json.dump(gradcam_report, f, indent=4)
    print(f"Saved quantitative Grad-CAM report to {gradcam_json_path}")

    # --- ASSET 2: UNCERTAINTY PLOT (EXACT SAME COHORT & np.std METRIC AS EVALUATION) ---
    print(f"Generating Predictive Uncertainty Plot (MC-Dropout np.std, N={len(y_test)} test samples)...")
    _, _, stds_zscore, _ = run_mc_dropout_batch(
        model, X_test_z, temperature=temperature, num_passes=50, seed=RANDOM_SEED
    )
    _, _, stds_mad, _ = run_mc_dropout_batch(
        model, X_test_m, temperature=temperature, num_passes=50, seed=RANDOM_SEED
    )

    plt.figure(figsize=(8, 6))
    sns.kdeplot(stds_zscore, fill=True, label='Z-Score (Baseline)', color='blue', alpha=0.5)
    sns.kdeplot(stds_mad, fill=True, label='MAD * 1.4826 Scaling', color='red', alpha=0.5)
    plt.title(f'MC-Dropout Epistemic Uncertainty (np.std, Test Split N={len(y_test)})\n(Frozen CNN Weights, T={temperature:.4f})')
    plt.xlabel('Mean Per-Class MC-Dropout Std (np.std)')
    plt.ylabel('Density of Predictions')
    plt.axvline(
        np.mean(stds_zscore), color='blue', linestyle='--',
        label=f'Z-Score Mean Std: {np.mean(stds_zscore):.5f}'
    )
    plt.axvline(
        np.mean(stds_mad), color='red', linestyle='--',
        label=f'MAD * 1.4826 Mean Std: {np.mean(stds_mad):.5f}'
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig('docs/assets/mad_uncertainty_plot.png', dpi=300)
    plt.close()

    print("Done! Assets saved in docs/assets/ and metrics in docs/reports/.")


if __name__ == '__main__':
    generate_assets()
