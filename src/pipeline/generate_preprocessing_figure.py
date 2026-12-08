import glob
import json
import os
import warnings
import lightkurve as lk
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

SPLITS_PATH = os.path.join('docs', 'manifests', 'dataset_splits_v2.json')
CACHE_DIR = os.path.expanduser('~/.cache/lightkurve/mastDownload/TESS')


def load_single_sector_spoc(tic_id='TIC 261136679'):
    """Load 1 SPOC sector from local lightkurve cache (or download from MAST if missing)."""
    num = tic_id.replace('TIC ', '').strip()
    pattern = os.path.join(CACHE_DIR, f'*{num.zfill(16)}*', '*lc.fits')
    matches = sorted(glob.glob(pattern))
    if matches:
        return lk.read(matches[0]), matches[0]
    search = lk.search_lightcurve(tic_id, mission='TESS', author='SPOC')
    if len(search) == 0:
        raise RuntimeError(f"No SPOC light curve found for {tic_id}")
    return search[0].download(), 'MAST'


def main():
    # Confirm target belongs to the frozen v2 cohort
    target_tic = 'TIC 261136679'
    with open(SPLITS_PATH, 'r') as f:
        splits = json.load(f)
    all_v2_tics = {t for sp in splits['splits'].values() for t in sp['tic_ids']}
    assert target_tic in all_v2_tics, f"{target_tic} not found in v2 cohort"

    lc, source = load_single_sector_spoc(target_tic)
    lc = lc.remove_nans()
    flattened_lc = lc.flatten(window_length=101)

    time_raw = lc.time.value
    flux_raw = lc.flux.value
    time_flat = flattened_lc.time.value
    flux_flat = flattened_lc.flux.value

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].scatter(time_raw, flux_raw, s=2, color='black', alpha=0.75)
    axes[0].set_title(f'Raw SPOC Light Curve — {target_tic} (1 Sector, TERNARY_V1 Contract)', fontweight='bold')
    axes[0].set_ylabel('Raw SAP/PDCSAP Flux (e-/s)')
    axes[0].grid(True, alpha=0.25)

    axes[1].scatter(time_flat, flux_flat, s=2, color='blue', alpha=0.75)
    axes[1].set_title('Detrended Light Curve (Savitzky-Golay High-Pass Filter, window_length=101)', color='blue', fontweight='bold')
    axes[1].set_xlabel('Time (BTJD)')
    axes[1].set_ylabel('Detrended Relative Flux')
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    save_path = os.path.join('static', 'raw_vs_detrended.png')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[SAVED] {save_path} (source: {source})")


if __name__ == '__main__':
    main()
