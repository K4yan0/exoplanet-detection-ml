import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.dataset_splits import (
    DATASET_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    create_and_save_splits,
    load_saved_splits,
    set_global_determinism,
    z_score_scale,
)


def create_1d_cnn(input_length):
    """
    Defines a modern 1D CNN architecture for exoplanet transit detection.
    """
    model = Sequential([
        Input(shape=(input_length, 1)),

        # Block 1: Detect basic local features
        Conv1D(filters=16, kernel_size=5, activation='relu'),
        MaxPooling1D(pool_size=2),

        # Block 2: Detect larger structural patterns (the 'U' shape)
        Conv1D(filters=32, kernel_size=5, activation='relu'),
        MaxPooling1D(pool_size=2),

        # Block 3: High-level feature extraction
        Conv1D(filters=64, kernel_size=5, activation='relu'),
        MaxPooling1D(pool_size=2),

        Flatten(),

        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(3, activation='softmax')  # 3 Classes: 0=Noise, 1=Planet, 2=EB
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def main():
    set_global_determinism(RANDOM_SEED)
    print(f"Global determinism set (RANDOM_SEED={RANDOM_SEED}, PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED')})")

    if not os.path.exists(DATASET_PATH):
        print(f"Error: Could not find dataset at {DATASET_PATH}")
        return

    print(f"Loading Ternary dataset from {DATASET_PATH}...")
    data = np.load(DATASET_PATH)
    if 'tic_ids' not in data:
        raise KeyError("Dataset missing 'tic_ids'. Run build_ternary_dataset.py first.")

    X_raw = data['X']
    Y = data['y']
    sequence_length = X_raw.shape[1]

    # Z-Score Normalization (TERNARY_V1 contract)
    X = z_score_scale(X_raw)
    print(f"Total Dataset Shape: {X.shape}, Labels Shape: {Y.shape}")

    # Create and freeze 3-way TIC-grouped stratified split (70% train / 15% val_cal / 15% test)
    create_and_save_splits(dataset_path=DATASET_PATH, splits_path=SPLITS_PATH, seed=RANDOM_SEED)
    train_idx, val_cal_idx, test_idx, split_manifest = load_saved_splits(
        splits_path=SPLITS_PATH, dataset_path=DATASET_PATH
    )

    X_train, y_train = X[train_idx], Y[train_idx]
    X_val, y_val = X[val_cal_idx], Y[val_cal_idx]

    print(
        f"Grouped Split Summary -> "
        f"Train: {len(train_idx)} ({split_manifest['splits']['train']['n_unique_tics']} TICs) | "
        f"Val-Cal: {len(val_cal_idx)} ({split_manifest['splits']['val_cal']['n_unique_tics']} TICs) | "
        f"Test (HELD OUT): {len(test_idx)} ({split_manifest['splits']['test']['n_unique_tics']} TICs)"
    )

    # Initialize the model
    print("\nInitializing 1D CNN model...")
    model = create_1d_cnn(input_length=sequence_length)

    # EarlyStopping monitors val_cal ONLY — test split is never touched
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    print("\n--- Starting Deep Learning Training (Train vs Val-Cal only) ---")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )

    print("\n--- Validation-Calibration Split Performance ---")
    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Val-Cal Accuracy: {accuracy * 100:.2f}%")
    print(f"Val-Cal Loss: {loss:.4f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\n[SUCCESS] Ternary Model successfully saved to {MODEL_PATH}")


if __name__ == '__main__':
    main()
