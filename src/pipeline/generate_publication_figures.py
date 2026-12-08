import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.dataset_splits import (
    DATASET_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    load_saved_splits,
    mad_scale,
    set_global_determinism,
    z_score_scale,
)
from src.core.xai import compute_integrated_gradients

XAI_REPORT_PATH = os.path.join('docs', 'reports', 'xai_consensus_v2.json')
ABLATION_REPORT_PATH = os.path.join('docs', 'reports', 'eb_ablation_v2.json')


def generate_mad_eb_flip_ig():
    with open(XAI_REPORT_PATH, 'r') as f:
        xai_rep = json.load(f)

    flipped = xai_rep['experiment_2_eb_mad_collapse_ig_diagnostic']['flipped_z_correct_to_mad_wrong']
    n_flipped = flipped['count']

    z_in = flipped['z_score']['energy_in_900_1100']['mean'] * 100.0
    z_out = flipped['z_score']['energy_outside_900_1100']['mean'] * 100.0
    m_in = flipped['mad_14826']['energy_in_900_1100']['mean'] * 100.0
    m_out = flipped['mad_14826']['energy_outside_900_1100']['mean'] * 100.0
    delta_in = flipped['delta_mad_minus_zscore']['energy_in_900_1100']['mean'] * 100.0

    # Pick concrete EB that flipped from EB (2) -> Planet (1) with strongest central collapse
    planet_flips = [t for t in flipped['per_target_details'] if t['mad_pred_class'] == 1]
    chosen = max(planet_flips, key=lambda t: t['delta_energy_900_1100'])
    chosen_tic = chosen['tic_id']
    chosen_test_local_idx = chosen['test_local_idx']

    data = np.load(DATASET_PATH)
    _, _, test_idx, _ = load_saved_splits(splits_path=SPLITS_PATH, dataset_path=DATASET_PATH)
    X_test_raw = data['X'][test_idx]
    tics_test = np.asarray(data['tic_ids'], dtype=str)[test_idx]
    assert tics_test[chosen_test_local_idx] == chosen_tic

    x_raw_single = X_test_raw[chosen_test_local_idx:chosen_test_local_idx + 1]
    x_z = z_score_scale(x_raw_single)
    x_m = mad_scale(x_raw_single)

    model = load_model(MODEL_PATH)
    ig_z = np.asarray(compute_integrated_gradients(model, x_z, m_steps=300, target_class=2), dtype=np.float64)
    ig_m = np.asarray(compute_integrated_gradients(model, x_m, m_steps=300, target_class=2), dtype=np.float64)

    fig = plt.figure(figsize=(14, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.25)

    # --- Left Panel: Cohort-level shift on the 12 flipped EBs ---
    ax_left = fig.add_subplot(gs[0, 0])
    x_pos = np.arange(2)
    width = 0.34

    bars_z = ax_left.bar(
        x_pos - width / 2, [z_out, z_in], width=width,
        color='#2563eb', edgecolor='black', label='Z-Score (Correct EB)'
    )
    bars_m = ax_left.bar(
        x_pos + width / 2, [m_out, m_in], width=width,
        color='#dc2626', edgecolor='black', label='MAD * 1.4826 (Flipped)'
    )

    for rect in bars_z:
        h = rect.get_height()
        ax_left.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f'{h:.2f}%', ha='center', va='bottom', fontsize=9.5, fontweight='bold')
    for rect in bars_m:
        h = rect.get_height()
        ax_left.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f'{h:.2f}%', ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    ax_left.annotate(
        f'+{delta_in:.2f} pts\ncentral collapse',
        xy=(1 + width / 2, m_in + 5.5),
        xytext=(1.02, 78),
        arrowprops=dict(arrowstyle='->', color='#991b1b', lw=1.5),
        fontsize=9.5, fontweight='bold', color='#991b1b', ha='center'
    )

    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels(['Out-of-Eclipse\n([0,900) ∪ [1100,2000))', 'Primary Eclipse\n([900, 1100])'], fontsize=10)
    ax_left.set_ylim(0, 94)
    ax_left.set_ylabel('Mean |IG| Attribution Energy Share (%)', fontsize=10)
    ax_left.set_title(f'IG Energy Redistribution on {n_flipped} Flipped Test EBs\n(Pre-Softmax EB Logit, m_steps=300)', fontsize=11, fontweight='bold')
    ax_left.grid(axis='y', alpha=0.25)
    ax_left.legend(loc='upper left', fontsize=9)

    # --- Right Panel: Concrete EB flipped to Planet ---
    sub_gs = gs[0, 1].subgridspec(2, 1, hspace=0.28)
    ax_top = fig.add_subplot(sub_gs[0, 0])
    ax_bot = fig.add_subplot(sub_gs[1, 0], sharex=ax_top)

    bins = np.arange(2000)
    for ax, x_arr, ig_arr, title_str, color_line in [
        (
            ax_top,
            x_z[0, :, 0],
            ig_z,
            f'{chosen_tic} — Z-Score | P(EB)={chosen["z_prob_eb"]*100:.2f}% (Correct EB) | [900,1100] IG={chosen["z_energy_900_1100"]*100:.2f}%',
            '#1d4ed8',
        ),
        (
            ax_bot,
            x_m[0, :, 0],
            ig_m,
            f'{chosen_tic} — MAD * 1.4826 | P(EB)={chosen["mad_prob_eb"]*100:.2f}% (Flipped: Planet) | [900,1100] IG={chosen["mad_energy_900_1100"]*100:.2f}%',
            '#b91c1c',
        ),
    ]:
        ax.axvspan(900, 1100, color='#fde68a', alpha=0.35, label='Primary Window [900, 1100]')
        ax.plot(bins, x_arr, color='black', linewidth=0.75, alpha=0.75, label='Normalized Flux')
        ax_ig = ax.twinx()
        ax_ig.fill_between(bins, 0, ig_arr, color=color_line, alpha=0.40, label='|IG| (Normalized)')
        ax_ig.set_ylim(0, 1.05)
        ax_ig.set_ylabel('|IG|', color=color_line, fontsize=9)
        ax_ig.tick_params(axis='y', colors=color_line, labelsize=8)
        ax.set_ylabel('Flux', fontsize=9)
        ax.set_title(title_str, fontsize=9.5, fontweight='bold')
        ax.grid(alpha=0.2)

    ax_bot.set_xlabel('Phase Bins (Primary Eclipse Centered at Bin 1000)', fontsize=10)
    plt.setp(ax_top.get_xticklabels(), visible=False)

    fig.suptitle(
        'Mechanism of MAD-Induced EB Collapse: Loss of Out-of-Eclipse Binary Cues',
        fontsize=13, fontweight='bold', y=0.98
    )
    out_path = os.path.join('docs', 'assets', 'mad_eb_flip_ig.png')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {out_path} (Right panel TIC: {chosen_tic})")
    return chosen_tic


def generate_eb_causal_ablation():
    with open(ABLATION_REPORT_PATH, 'r') as f:
        abl = json.load(f)

    n_ebs = abl['cohort']['n_ebs']
    cond_keys = ['central_eclipse_900_1100', 'random_out_of_eclipse_200', 'top200_ig_out_of_eclipse']
    cond_labels = ['Central Eclipse\n[900, 1100]', 'Random Out-of-Eclipse\n(200 bins, 5 draws)', 'Top-200 IG\nOut-of-Eclipse']

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    fill_titles = [
        ('zero', 'Fill Mode: Zero Clamping (x = 0.0)'),
        ('gaussian_mad', 'Fill Mode: Calibrated Out-of-Eclipse Gaussian Noise'),
    ]

    x_pos = np.arange(len(cond_keys))
    width = 0.52

    for ax, (fm_key, title) in zip(axes, fill_titles):
        fm = abl['fill_modes'][fm_key]
        conds = fm['conditions']

        flip_noise = np.array([conds[k]['flip_to_noise_rate'] * 100.0 for k in cond_keys])
        flip_planet = np.array([conds[k]['flip_to_planet_rate'] * 100.0 for k in cond_keys])
        total_flip = flip_noise + flip_planet
        mean_drops = [conds[k]['eb_prob_drop']['mean'] for k in cond_keys]

        ax.bar(x_pos, flip_noise, width=width, color='#ef4444', edgecolor='black', label='Flipped -> Noise (0)')
        ax.bar(x_pos, flip_planet, width=width, bottom=flip_noise, color='#10b981', edgecolor='black', label='Flipped -> Planet (1)')

        for i in range(len(cond_keys)):
            ax.text(
                x_pos[i], total_flip[i] + 0.6,
                f'{total_flip[i]:.2f}%\n(ΔP={mean_drops[i]:+.4f})',
                ha='center', va='bottom', fontsize=9, fontweight='bold'
            )

        # Annotate Wilcoxon p-values cleanly
        w_top_rand = fm['wilcoxon_top200_ig_vs_random_out_of_eclipse']['p_value']
        w_cent_top = fm['wilcoxon_central_vs_top200_ig_out_of_eclipse']['p_value']

        y_bracket = max(total_flip[1], total_flip[2]) + 5.8
        ax.plot([1, 1, 2, 2], [y_bracket - 0.8, y_bracket, y_bracket, y_bracket - 0.8], color='black', lw=1.3)
        p_txt = f"p = {w_top_rand:.2e}" if w_top_rand < 1e-3 else f"p = {w_top_rand:.4f}"
        ax.text(1.5, y_bracket + 0.4, f'Wilcoxon ΔP\n{p_txt}', ha='center', va='bottom', fontsize=8.8, fontweight='bold')

        ax.text(
            0.03, 0.96,
            f'Central vs Top-200 IG (ΔP): p = {w_cent_top:.4f}',
            transform=ax.transAxes, ha='left', va='top', fontsize=8.8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8fafc', edgecolor='#cbd5e1')
        )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(cond_labels, fontsize=9.5)
        ax.set_ylim(0, 24)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.grid(axis='y', alpha=0.25)
        ax.legend(loc='upper right', fontsize=9)

    axes[0].set_ylabel(f'Misclassification Flip Rate Out of EB Class (%, N={n_ebs})', fontsize=10)
    fig.suptitle(
        f'Systematic Causal EB Ablation (N={n_ebs} Test EBs, Calibrated T=1.3986): Double Dissociation',
        fontsize=13, fontweight='bold'
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join('docs', 'assets', 'eb_causal_ablation.png')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[SAVED] {out_path}")


def main():
    set_global_determinism(RANDOM_SEED)
    chosen_tic = generate_mad_eb_flip_ig()
    generate_eb_causal_ablation()
    return chosen_tic


if __name__ == '__main__':
    main()
