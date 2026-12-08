import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.dataset_splits import (
    CALIBRATION_PATH,
    DATASET_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    get_file_sha256,
    load_saved_splits,
)

MANIFEST_V2_PATH = os.path.join('docs', 'manifests', 'v2_reproducibility_manifest.json')


def _pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except Exception:
        return 'unknown'


def main():
    train_idx, val_cal_idx, test_idx, split_manifest = load_saved_splits(
        splits_path=SPLITS_PATH, dataset_path=DATASET_PATH
    )
    data = np.load(DATASET_PATH)
    y = data['y']

    with open(CALIBRATION_PATH, 'r') as f:
        calib = json.load(f)

    manifest = {
        'version': 'v2.0.0',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'random_seed': RANDOM_SEED,
        'determinism': {
            'PYTHONHASHSEED': os.environ.get('PYTHONHASHSEED', str(RANDOM_SEED)),
            'python_random_seed': RANDOM_SEED,
            'numpy_seed': RANDOM_SEED,
            'tensorflow_seed': RANDOM_SEED,
        },
        'dataset': {
            'path': DATASET_PATH.replace('\\', '/'),
            'sha256_hash': get_file_sha256(DATASET_PATH),
            'total_samples': int(len(y)),
            'total_unique_tics': int(split_manifest['total_unique_tics']),
            'class_counts': {
                '0_noise': int(np.sum(y == 0)),
                '1_planet': int(np.sum(y == 1)),
                '2_eb': int(np.sum(y == 2)),
            },
            'splits_manifest_path': SPLITS_PATH.replace('\\', '/'),
            'splits_manifest_sha256': get_file_sha256(SPLITS_PATH),
            'split_strategy': split_manifest['split_strategy'],
            'splits_summary': {
                'train': {
                    'n_samples': int(len(train_idx)),
                    'n_unique_tics': int(split_manifest['splits']['train']['n_unique_tics']),
                    'class_counts': split_manifest['splits']['train']['class_counts'],
                },
                'val_cal': {
                    'n_samples': int(len(val_cal_idx)),
                    'n_unique_tics': int(split_manifest['splits']['val_cal']['n_unique_tics']),
                    'class_counts': split_manifest['splits']['val_cal']['class_counts'],
                },
                'test': {
                    'n_samples': int(len(test_idx)),
                    'n_unique_tics': int(split_manifest['splits']['test']['n_unique_tics']),
                    'class_counts': split_manifest['splits']['test']['class_counts'],
                },
            },
        },
        'model': {
            'path': MODEL_PATH.replace('\\', '/'),
            'sha256_hash': get_file_sha256(MODEL_PATH),
            'architecture': '1D CNN Ternary Classifier (Conv1D 16->32->64, Dense 64, Dropout 0.3, Dense 3 Softmax)',
            'loss': 'sparse_categorical_crossentropy',
            'optimizer': 'adam',
        },
        'calibration': {
            'path': CALIBRATION_PATH.replace('\\', '/'),
            'sha256_hash': get_file_sha256(CALIBRATION_PATH),
            'temperature': float(calib['temperature']),
            'calibration_split': calib['calibration_split'],
            'val_cal_uncalibrated_ece': float(calib['uncalibrated_ece']),
            'val_cal_calibrated_ece': float(calib['calibrated_ece']),
        },
        'preprocessing_contract': {
            'version': 'TERNARY_V1',
            'sectors_used': 1,
            'outlier_removal': False,
            'filter': 'Savitzky-Golay',
            'window_length': 101,
            'phase_folded': True,
            'num_bins': 2000,
            'scaling_baseline': 'Z-Score (Mean/Std)',
            'scaling_intervention': 'MAD * 1.4826',
            'mc_dropout_metric': 'mean per-class np.std across 50 passes',
        },
        'environment': {
            'os': platform.platform(),
            'python_version': platform.python_version(),
            'tensorflow_version': _pkg_version('tensorflow'),
            'keras_version': _pkg_version('keras'),
            'lightkurve_version': _pkg_version('lightkurve'),
            'numpy_version': _pkg_version('numpy'),
            'pandas_version': _pkg_version('pandas'),
            'scipy_version': _pkg_version('scipy'),
            'scikit-learn_version': _pkg_version('scikit-learn'),
        },
    }

    os.makedirs(os.path.dirname(MANIFEST_V2_PATH), exist_ok=True)
    with open(MANIFEST_V2_PATH, 'w') as f:
        json.dump(manifest, f, indent=4)

    print(f"[SAVED] Reproducibility manifest written to {MANIFEST_V2_PATH}")
    print(f"  Dataset SHA-256:     {manifest['dataset']['sha256_hash']}")
    print(f"  Model SHA-256:       {manifest['model']['sha256_hash']}")
    print(f"  Calibration SHA-256: {manifest['calibration']['sha256_hash']}")


if __name__ == '__main__':
    main()
