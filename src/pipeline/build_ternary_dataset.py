import concurrent.futures
import glob
import json
import os
import warnings
import lightkurve as lk
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
CACHE_DIR = os.path.expanduser('~/.cache/lightkurve/mastDownload/TESS')


def canonical_tic_id(star_id):
    """Normalizes TIC identifiers (e.g. 'TIC TIC 0185259483' -> 'TIC 185259483')."""
    cleaned = star_id.replace("TIC ", "").strip()
    if cleaned.isdigit():
        return f"TIC {int(cleaned)}"
    return star_id.replace("TIC TIC ", "TIC ").strip()


def load_cached_lightcurve(clean_star_id):
    """Return the first cached SPOC/TESS light curve FITS from local lightkurve cache if available."""
    raw_num = clean_star_id.replace("TIC ", "").strip()
    if not raw_num.isdigit():
        return None
    zero_padded = raw_num.zfill(16)
    pattern = os.path.join(CACHE_DIR, f'*{zero_padded}*', '*lc.fits')
    matches = sorted(glob.glob(pattern))
    for path in matches:
        try:
            lc = lk.read(path)
            if lc is not None:
                return lc
        except Exception:
            continue
    return None


def fetch_single_lightcurve(clean_star_id):
    """Load from local lightkurve cache first; fall back to MAST search+download."""
    lc = load_cached_lightcurve(clean_star_id)
    if lc is not None:
        return lc
    search_result = lk.search_lightcurve(clean_star_id, mission='TESS', author='SPOC')
    if len(search_result) == 0:
        return None
    return search_result[0].download()


def generate_sample(flattened_lc, period, epoch, num_bins=2000):
    """Folds and bins an already flattened light curve."""
    folded_lc = flattened_lc.fold(period=period, epoch_time=epoch)
    binned_lc = folded_lc.bin(bins=num_bins)
    
    flux = binned_lc.flux.value
    
    if np.isnan(flux).any():
        flux = pd.Series(flux).interpolate(limit_direction='both').values
        
    if len(flux) != num_bins:
        return None
        
    if not np.isfinite(flux).all():
        return None
        
    return np.asarray(flux, dtype=np.float64)


def _process_planet_item(item):
    clean_star_id, params = item
    try:
        lc = fetch_single_lightcurve(clean_star_id)
        if lc is None:
            return None
        lc = lc.remove_nans()
        if len(lc) < 200:
            return None
        if np.nanmedian(lc.flux.value) <= 0:
            return None

        flattened_lc = lc.flatten(window_length=101)
        true_period = params['period']
        true_epoch = params['epoch']

        flux_pos = generate_sample(flattened_lc, true_period, true_epoch)
        mangled_period = true_period * 1.345
        shifted_epoch = true_epoch + (true_period * 0.5)
        flux_neg = generate_sample(flattened_lc, mangled_period, shifted_epoch)

        if flux_pos is not None and flux_neg is not None:
            return clean_star_id, flux_pos, flux_neg
    except Exception as e:
        print(f"  [WARN] Skipped {clean_star_id}: {e}", flush=True)
    return None


def _process_eb_item(item):
    clean_star_id, params = item
    try:
        lc = fetch_single_lightcurve(clean_star_id)
        if lc is None:
            return None
        lc = lc.remove_nans()
        if len(lc) < 200:
            return None
        if np.nanmedian(lc.flux.value) <= 0:
            return None

        flattened_lc = lc.flatten(window_length=101)
        flux_eb = generate_sample(flattened_lc, params['period'], params['epoch'])
        if flux_eb is not None:
            return clean_star_id, flux_eb
    except Exception as e:
        print(f"  [WARN] Skipped {clean_star_id}: {e}", flush=True)
    return None


def main():
    json_path_pos = os.path.join('data', 'tess_positive_targets.json')
    json_path_eb = os.path.join('data', 'tess_eb_targets.json')
        
    with open(json_path_pos, 'r') as f:
        targets_pos = json.load(f)
    with open(json_path_eb, 'r') as f:
        targets_eb = json.load(f)
        
    print(f"Loaded {len(targets_pos)} Planets and {len(targets_eb)} EBs", flush=True)
    
    X_list = []
    y_list = []
    tic_ids_list = []
    seen_planet_tics = set()
    
    max_samples = 300

    # Deduplicate canonical planet items while preserving order, prioritizing cached targets first
    planet_items_cached, planet_items_uncached = [], []
    seen_keys = set()
    for star_id, params in targets_pos.items():
        cid = canonical_tic_id(star_id)
        if cid in seen_keys:
            continue
        seen_keys.add(cid)
        if load_cached_lightcurve(cid) is not None:
            planet_items_cached.append((cid, params))
        else:
            planet_items_uncached.append((cid, params))
    planet_queue = planet_items_cached + planet_items_uncached
    print(f"\n--- Processing PLANETS & NOISE (cached={len(planet_items_cached)}, uncached={len(planet_items_uncached)}) ---", flush=True)

    pos_count = 0
    # 1. Process cached planets fast sequentially
    for item in planet_items_cached:
        if pos_count >= max_samples:
            break
        res = _process_planet_item(item)
        if res is not None:
            cid, flux_pos, flux_neg = res
            X_list.extend([flux_pos, flux_neg])
            y_list.extend([1, 0])
            tic_ids_list.extend([cid, cid])
            seen_planet_tics.add(cid)
            pos_count += 1
            if pos_count % 25 == 0:
                print(f"  Planet cached progress: {pos_count}/{max_samples}", flush=True)

    # 2. Fetch remaining planets concurrently
    if pos_count < max_samples:
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
            batch_iter = iter(planet_items_uncached)
            in_flight = {}
            for _ in range(min(24, len(planet_items_uncached))):
                nxt = next(batch_iter, None)
                if nxt is None:
                    break
                in_flight[executor.submit(_process_planet_item, nxt)] = nxt
            while in_flight and pos_count < max_samples:
                done, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    in_flight.pop(fut)
                    res = fut.result()
                    if res is not None and pos_count < max_samples:
                        cid, flux_pos, flux_neg = res
                        X_list.extend([flux_pos, flux_neg])
                        y_list.extend([1, 0])
                        tic_ids_list.extend([cid, cid])
                        seen_planet_tics.add(cid)
                        pos_count += 1
                        if pos_count % 25 == 0 or pos_count == max_samples:
                            print(f"  Planet download progress: {pos_count}/{max_samples}", flush=True)
                    if pos_count < max_samples:
                        nxt = next(batch_iter, None)
                        if nxt is not None:
                            in_flight[executor.submit(_process_planet_item, nxt)] = nxt

    # Process Eclipsing Binaries
    eb_items_cached, eb_items_uncached = [], []
    seen_eb_keys = set()
    for star_id, params in targets_eb.items():
        cid = canonical_tic_id(star_id)
        if cid in seen_planet_tics or cid in seen_eb_keys:
            continue
        seen_eb_keys.add(cid)
        if load_cached_lightcurve(cid) is not None:
            eb_items_cached.append((cid, params))
        else:
            eb_items_uncached.append((cid, params))

    print(f"\n--- Processing ECLIPSING BINARIES (cached={len(eb_items_cached)}, uncached={len(eb_items_uncached)}) ---", flush=True)
    eb_count = 0
    for item in eb_items_cached:
        if eb_count >= max_samples:
            break
        res = _process_eb_item(item)
        if res is not None:
            cid, flux_eb = res
            X_list.append(flux_eb)
            y_list.append(2)
            tic_ids_list.append(cid)
            eb_count += 1
            if eb_count % 25 == 0:
                print(f"  EB cached progress: {eb_count}/{max_samples}", flush=True)

    if eb_count < max_samples:
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as executor:
            batch_iter = iter(eb_items_uncached)
            in_flight = {}
            for _ in range(min(24, len(eb_items_uncached))):
                nxt = next(batch_iter, None)
                if nxt is None:
                    break
                in_flight[executor.submit(_process_eb_item, nxt)] = nxt
            while in_flight and eb_count < max_samples:
                done, _ = concurrent.futures.wait(
                    in_flight.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done:
                    in_flight.pop(fut)
                    res = fut.result()
                    if res is not None and eb_count < max_samples:
                        cid, flux_eb = res
                        X_list.append(flux_eb)
                        y_list.append(2)
                        tic_ids_list.append(cid)
                        eb_count += 1
                        if eb_count % 25 == 0 or eb_count == max_samples:
                            print(f"  EB download progress: {eb_count}/{max_samples}", flush=True)
                    if eb_count < max_samples:
                        nxt = next(batch_iter, None)
                        if nxt is not None:
                            in_flight[executor.submit(_process_eb_item, nxt)] = nxt

    # Finalize
    X = np.array(X_list)
    Y = np.array(y_list)
    TICS = np.array(tic_ids_list)
    assert len(X) > 0, "No samples were built!"
    
    print("\n--- Final Dataset Summary ---", flush=True)
    print(f"X Matrix Shape: {X.shape}")
    print(f"Y Vector Shape: {Y.shape}")
    print(f"TIC IDs Shape: {TICS.shape} (Unique TICs: {len(np.unique(TICS))})")
    print(f"Label 0 (Noise): {np.sum(Y==0)}")
    print(f"Label 1 (Planet): {np.sum(Y==1)}")
    print(f"Label 2 (EB): {np.sum(Y==2)}")
    
    # Empirical BTJD centering check via argmin distribution
    for lbl, name in [(1, 'Planet'), (2, 'EB')]:
        argmins = np.argmin(X[Y == lbl], axis=1)
        in_center_200 = float(np.mean((argmins >= 900) & (argmins <= 1100)) * 100.0)
        in_center_300 = float(np.mean((argmins >= 850) & (argmins <= 1150)) * 100.0)
        print(
            f"Argmin {name}: median={np.median(argmins):.1f}, mean={np.mean(argmins):.1f}, "
            f"std={np.std(argmins):.1f}, in_[900,1100]={in_center_200:.1f}%, in_[850,1150]={in_center_300:.1f}%"
        )
    eb_argmins = np.argmin(X[Y == 2], axis=1)
    assert 900.0 <= float(np.median(eb_argmins)) <= 1100.0, (
        f"EB argmin median {np.median(eb_argmins):.1f} is not centered near bin 1000 (phase 0.0)!"
    )
    
    save_dir = os.path.join('data', 'tess_ml_arrays')
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'tess_dataset_ternary.npz')
    
    np.savez(save_path, X=X, y=Y, tic_ids=TICS)
    print(f"\nTernary Dataset successfully saved to: {save_path}", flush=True)

if __name__ == '__main__':
    main()

if __name__ == '__main__':
    main()
