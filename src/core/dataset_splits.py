import hashlib
import json
import os
import random
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

RANDOM_SEED = 42
DATASET_PATH = os.path.join('data', 'tess_ml_arrays', 'tess_dataset_ternary.npz')
SPLITS_PATH = os.path.join('docs', 'manifests', 'dataset_splits_v2.json')
MODEL_PATH = os.path.join('data', 'models', 'exoplanet_cnn_v2_ternary.keras')
CALIBRATION_PATH = os.path.join('data', 'models', 'calibration_params.json')


def set_global_determinism(seed=RANDOM_SEED):
    """Fix all RNG seeds for strict reproducibility."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


def get_file_sha256(filepath):
    """Return the lowercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def sanitize_raw_flux(X_raw):
    """Replace NaN/Inf in raw binned flux with baseline 1.0 per TERNARY_V1."""
    return np.nan_to_num(X_raw, nan=1.0, posinf=1.0, neginf=1.0)


def z_score_scale(X_raw):
    """Per-sample Z-score normalization -> shape (N, L, 1)."""
    X_clean = sanitize_raw_flux(X_raw)
    mean = np.mean(X_clean, axis=1, keepdims=True)
    std = np.std(X_clean, axis=1, keepdims=True)
    X_scaled = (X_clean - mean) / (std + 1e-8)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    return X_scaled.reshape((X_clean.shape[0], X_clean.shape[1], 1))


def mad_scale(X_raw):
    """Per-sample MAD * 1.4826 robust scaling -> shape (N, L, 1)."""
    X_clean = sanitize_raw_flux(X_raw)
    median = np.median(X_clean, axis=1, keepdims=True)
    mad = np.median(np.abs(X_clean - median), axis=1, keepdims=True)
    mad = np.where(mad == 0, 1e-8, mad)
    X_scaled = (X_clean - median) / (mad * 1.4826)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    return X_scaled.reshape((X_clean.shape[0], X_clean.shape[1], 1))


def _class_counts(y_subset):
    return {
        '0_noise': int(np.sum(y_subset == 0)),
        '1_planet': int(np.sum(y_subset == 1)),
        '2_eb': int(np.sum(y_subset == 2)),
    }


def _assert_disjoint_splits(y, tic_ids, train_idx, val_cal_idx, test_idx):
    n_total = len(y)
    assert len(set(train_idx) & set(val_cal_idx)) == 0, "Sample overlap: train vs val_cal"
    assert len(set(train_idx) & set(test_idx)) == 0, "Sample overlap: train vs test"
    assert len(set(val_cal_idx) & set(test_idx)) == 0, "Sample overlap: val_cal vs test"
    assert len(train_idx) + len(val_cal_idx) + len(test_idx) == n_total, "Splits do not cover full dataset"

    train_tics = set(tic_ids[train_idx].tolist())
    val_tics = set(tic_ids[val_cal_idx].tolist())
    test_tics = set(tic_ids[test_idx].tolist())

    assert train_tics.isdisjoint(val_tics), f"TIC leakage train<->val_cal: {train_tics & val_tics}"
    assert train_tics.isdisjoint(test_tics), f"TIC leakage train<->test: {train_tics & test_tics}"
    assert val_tics.isdisjoint(test_tics), f"TIC leakage val_cal<->test: {val_tics & test_tics}"


def create_and_save_splits(dataset_path=DATASET_PATH, splits_path=SPLITS_PATH, seed=RANDOM_SEED):
    """
    Create a deterministic 70% train / 15% val_cal / 15% test split grouped by TIC ID
    and stratified by class using 20-fold StratifiedGroupKFold (14 / 3 / 3 folds).
    """
    data = np.load(dataset_path)
    if 'tic_ids' not in data:
        raise KeyError(f"{dataset_path} does not contain 'tic_ids'. Rebuild dataset first.")

    y = data['y']
    tic_ids = np.asarray(data['tic_ids'], dtype=str)
    X_dummy = np.zeros((len(y), 1))

    # 20 folds -> 14 train (70%), 3 val_cal (15%), 3 test (15%)
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    test_folds = {0, 1, 2}
    val_folds = {3, 4, 5}

    train_idx, val_cal_idx, test_idx = [], [], []
    for fold_id, (_, fold_val_idx) in enumerate(sgkf.split(X_dummy, y, groups=tic_ids)):
        if fold_id in test_folds:
            test_idx.extend(fold_val_idx.tolist())
        elif fold_id in val_folds:
            val_cal_idx.extend(fold_val_idx.tolist())
        else:
            train_idx.extend(fold_val_idx.tolist())

    train_idx = np.sort(np.asarray(train_idx, dtype=int))
    val_cal_idx = np.sort(np.asarray(val_cal_idx, dtype=int))
    test_idx = np.sort(np.asarray(test_idx, dtype=int))

    _assert_disjoint_splits(y, tic_ids, train_idx, val_cal_idx, test_idx)

    def _pack(indices):
        tics_unique = sorted(set(tic_ids[indices].tolist()))
        return {
            'n_samples': int(len(indices)),
            'n_unique_tics': int(len(tics_unique)),
            'class_counts': _class_counts(y[indices]),
            'indices': indices.tolist(),
            'tic_ids': tics_unique,
        }

    manifest = {
        'dataset_path': dataset_path.replace('\\', '/'),
        'dataset_sha256': get_file_sha256(dataset_path),
        'random_seed': int(seed),
        'split_strategy': 'StratifiedGroupKFold(n_splits=20, shuffle=True, group=tic_ids): 14 train / 3 val_cal / 3 test',
        'total_samples': int(len(y)),
        'total_unique_tics': int(len(set(tic_ids.tolist()))),
        'splits': {
            'train': _pack(train_idx),
            'val_cal': _pack(val_cal_idx),
            'test': _pack(test_idx),
        },
    }

    os.makedirs(os.path.dirname(splits_path), exist_ok=True)
    with open(splits_path, 'w') as f:
        json.dump(manifest, f, indent=4)

    return train_idx, val_cal_idx, test_idx, manifest


def load_saved_splits(splits_path=SPLITS_PATH, dataset_path=DATASET_PATH):
    """Load frozen split indices and verify dataset hash and TIC-ID disjointness."""
    if not os.path.exists(splits_path):
        raise FileNotFoundError(f"Saved splits file not found at {splits_path}. Run train_model.py first.")

    with open(splits_path, 'r') as f:
        manifest = json.load(f)

    current_hash = get_file_sha256(dataset_path)
    if manifest['dataset_sha256'] != current_hash:
        raise ValueError(
            f"Dataset SHA-256 mismatch! Splits expect {manifest['dataset_sha256']}, "
            f"but {dataset_path} has {current_hash}."
        )

    data = np.load(dataset_path)
    y = data['y']
    tic_ids = np.asarray(data['tic_ids'], dtype=str)

    train_idx = np.asarray(manifest['splits']['train']['indices'], dtype=int)
    val_cal_idx = np.asarray(manifest['splits']['val_cal']['indices'], dtype=int)
    test_idx = np.asarray(manifest['splits']['test']['indices'], dtype=int)

    _assert_disjoint_splits(y, tic_ids, train_idx, val_cal_idx, test_idx)
    return train_idx, val_cal_idx, test_idx, manifest
