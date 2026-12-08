import os
import sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.dataset_splits import set_global_determinism
from src.core.inference import predict_planet, extract_logits


def _build_dummy_cnn():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(2000, 1)),
        tf.keras.layers.Conv1D(filters=4, kernel_size=5, activation='relu'),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(3, activation='softmax'),
    ])
    return model


def test_temperature_one_matches_raw():
    set_global_determinism(42)
    model = _build_dummy_cnn()
    rng = np.random.default_rng(42)
    X_scaled = rng.normal(size=(1, 2000, 1)).astype(np.float32)

    details_t1 = predict_planet(model, X_scaled, n_iterations=25, temperature=1.0, return_details=True)
    pred = np.asarray(details_t1['prediction'])
    raw = np.asarray(details_t1['raw_prediction'])

    assert details_t1['temperature'] == 1.0
    assert np.allclose(pred, raw, atol=1e-7, rtol=1e-7), f"Expected prediction == raw_prediction at T=1.0, diff={np.max(np.abs(pred - raw))}"
    assert np.isclose(np.sum(pred), 1.0, atol=1e-6)

    # Also verify deterministic forward pass matches extract_logits softmax at T=1.0
    X_t = tf.convert_to_tensor(X_scaled, dtype=tf.float32)
    logits = extract_logits(model, X_t, training=False)
    model_probs = model(X_t, training=False).numpy()
    logit_probs = tf.nn.softmax(logits, axis=-1).numpy()
    assert np.allclose(model_probs, logit_probs, atol=1e-6), f"Logit softmax mismatch: {model_probs} vs {logit_probs}"

    # Verify non-unit temperature softens entropy relative to raw
    details_t2 = predict_planet(model, X_scaled, n_iterations=25, temperature=2.5, return_details=True)
    pred_t2 = np.asarray(details_t2['prediction'])
    raw_t2 = np.asarray(details_t2['raw_prediction'])
    assert np.max(pred_t2) <= np.max(raw_t2) + 1e-7
    assert np.isclose(np.sum(pred_t2), 1.0, atol=1e-6)
    print("[PASS] test_temperature_one_matches_raw: prediction == raw_prediction at T=1.0 within 1e-7.")


if __name__ == '__main__':
    test_temperature_one_matches_raw()
