import json
import os
import numpy as np
import tensorflow as tf

DEFAULT_CALIBRATION_PATH = os.path.join('data', 'models', 'calibration_params.json')


def load_calibration_temperature(calib_path=DEFAULT_CALIBRATION_PATH):
    """Load scalar temperature T from calibration_params.json (defaults to 1.0)."""
    if calib_path and os.path.exists(calib_path):
        with open(calib_path, 'r') as f:
            data = json.load(f)
        temp = float(data.get('temperature', 1.0))
        if temp > 0.0:
            return temp
    return 1.0


def extract_logits(model, X_tensor, training=False):
    """
    Extract raw pre-softmax logits from the final Dense layer of the 1D CNN.
    Supports both Sequential and Functional models whose final layer is Dense(..., activation='softmax').
    """
    x = X_tensor
    for layer in model.layers[:-1]:
        # InputLayer is a no-op or skipped cleanly in Functional/Sequential iteration
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        try:
            x = layer(x, training=training)
        except TypeError:
            x = layer(x)

    last_layer = model.layers[-1]
    logits = tf.matmul(x, last_layer.kernel)
    if last_layer.bias is not None:
        logits = logits + last_layer.bias
    return logits


def normalize_flux(flux):
    """Applies Z-Score Normalization (Mean & Std) to match train_model.py. No clipping."""
    X_raw = np.array([flux])
    X_raw = np.nan_to_num(X_raw, nan=1.0, posinf=1.0, neginf=1.0)

    mean = np.mean(X_raw, axis=1, keepdims=True)
    std = np.std(X_raw, axis=1, keepdims=True)

    X_scaled = (X_raw - mean) / (std + 1e-8)
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)

    # Check if a massive flare is throwing off the Z-score (basic heuristic veto)
    veto_triggered = bool(np.max(X_scaled) > 10.0)

    metadata = {
        'mean': float(mean[0][0]),
        'std': float(std[0][0])
    }

    return X_scaled, veto_triggered, metadata


def predict_planet(model, X_scaled, n_iterations=50, temperature=None, return_details=False):
    """
    Runs the 1D CNN model using Monte Carlo Dropout for uncertainty estimation (Ternary Classifier),
    applying backend Temperature Scaling directly on the pre-softmax logits.

    Uncertainty metric: per-class standard deviation (np.std) across MC-Dropout passes.
    """
    if temperature is None:
        temperature = load_calibration_temperature()
    temperature = float(temperature)
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")

    X = np.asarray(X_scaled, dtype=np.float32).reshape((1, 2000, 1))
    X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)

    raw_passes = []
    calibrated_passes = []
    for _ in range(n_iterations):
        logits = extract_logits(model, X_tensor, training=True)
        raw_probs = tf.nn.softmax(logits, axis=-1)[0].numpy()
        cal_probs = tf.nn.softmax(logits / temperature, axis=-1)[0].numpy()
        raw_passes.append(raw_probs)
        calibrated_passes.append(cal_probs)

    raw_passes = np.asarray(raw_passes, dtype=np.float64)
    calibrated_passes = np.asarray(calibrated_passes, dtype=np.float64)

    mean_calibrated = np.mean(calibrated_passes, axis=0).tolist()
    mean_raw = np.mean(raw_passes, axis=0).tolist()
    uncertainties = np.std(calibrated_passes, axis=0).tolist()

    if return_details:
        return {
            'prediction': mean_calibrated,
            'raw_prediction': mean_raw,
            'uncertainty': uncertainties,
            'temperature': temperature,
        }

    return mean_calibrated, uncertainties
