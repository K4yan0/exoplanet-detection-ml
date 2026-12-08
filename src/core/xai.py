import numpy as np
import shap
import tensorflow as tf

from src.core.dataset_splits import (
    DATASET_PATH,
    RANDOM_SEED,
    SPLITS_PATH,
    load_saved_splits,
    z_score_scale,
)
from src.core.inference import extract_logits, load_calibration_temperature


def build_logits_model(model):
    """
    Construct a Functional model outputting raw pre-softmax logits with Dropout fixed to inference mode.
    Used so Grad-CAM, Integrated Gradients, and SHAP all differentiate pre-softmax logits.
    """
    cached = getattr(model, '_cached_logits_model', None)
    if cached is not None:
        return cached

    input_shape = tuple(model.input_shape[1:])
    inp = tf.keras.Input(shape=input_shape)
    x = inp
    for layer in model.layers[:-1]:
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        if 'dropout' in layer.name.lower():
            x = layer(x, training=False)
        else:
            x = layer(x)

    last_layer = model.layers[-1]
    use_bias = last_layer.bias is not None
    logits_dense = tf.keras.layers.Dense(
        units=last_layer.units,
        activation=None,
        use_bias=use_bias,
        name=f'{last_layer.name}_logits',
    )
    logits_out = logits_dense(x)
    logits_dense.set_weights(last_layer.get_weights())

    logits_model = tf.keras.Model(inputs=inp, outputs=logits_out)
    model._cached_logits_model = logits_model
    return logits_model


def load_train_noise_background(
    n_samples=50,
    seed=RANDOM_SEED,
    dataset_path=DATASET_PATH,
    splits_path=SPLITS_PATH,
):
    """
    Sample n_samples Z-score-normalized Noise (class 0) curves exclusively from the frozen train split.
    Guarantees zero leakage from val_cal or test splits.
    """
    train_idx, _, _, _ = load_saved_splits(splits_path=splits_path, dataset_path=dataset_path)
    data = np.load(dataset_path)
    y = data['y']
    train_noise_idx = train_idx[y[train_idx] == 0]
    if len(train_noise_idx) < n_samples:
        raise ValueError(f"Requested {n_samples} train Noise curves, found only {len(train_noise_idx)}")

    rng = np.random.default_rng(seed)
    chosen_idx = np.sort(rng.choice(train_noise_idx, size=n_samples, replace=False))
    return z_score_scale(data['X'][chosen_idx]).astype(np.float32)


def compute_gradcam(model, X_scaled, layer_name, target_class=1):
    """Computes 1D Grad-CAM for a given convolutional layer w.r.t. pre-softmax logits."""
    X = np.asarray(X_scaled, dtype=np.float32).reshape((1, 2000, 1))
    X_tensor = tf.convert_to_tensor(X, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(X_tensor)

        x_layer = X_tensor
        conv_output = None

        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if 'dropout' in layer.name.lower():
                x_layer = layer(x_layer, training=False)
            elif layer == model.layers[-1]:
                # Bypass final softmax activation to differentiate pre-softmax logits
                x_layer = tf.matmul(x_layer, layer.kernel)
                if layer.bias is not None:
                    x_layer = x_layer + layer.bias
            else:
                x_layer = layer(x_layer)

            if layer.name == layer_name:
                conv_output = x_layer
                tape.watch(conv_output)

        loss = x_layer[:, target_class]

    grads = tape.gradient(loss, conv_output)
    if grads is None:
        return [0.0] * 2000

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    heatmap = tf.reduce_sum(tf.multiply(conv_output[0], pooled_grads), axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)

    max_heat = tf.math.reduce_max(heatmap)
    if max_heat > 0:
        heatmap /= max_heat

    heatmap = heatmap.numpy()
    if len(heatmap) == 0:
        return [0.0] * 2000

    original_x = np.linspace(0, 1, 2000)
    heatmap_x = np.linspace(0, 1, len(heatmap))
    return np.interp(original_x, heatmap_x, heatmap).tolist()


def compute_integrated_gradients(
    model,
    X_scaled,
    m_steps=300,
    target_class=1,
    return_details=False,
):
    """
    Computes Integrated Gradients w.r.t. pre-softmax logits using trapezoidal quadrature
    from a zero (flat Z-score mean) baseline.
    """
    X = tf.cast(np.asarray(X_scaled, dtype=np.float32).reshape((1, 2000, 1)), tf.float32)
    baseline = tf.zeros_like(X)

    alphas = tf.linspace(start=0.0, stop=1.0, num=m_steps + 1)
    alphas_x = alphas[:, tf.newaxis, tf.newaxis, tf.newaxis]

    interpolated_images = baseline + alphas_x * (X - baseline)
    interpolated_images = tf.reshape(interpolated_images, (m_steps + 1, 2000, 1))

    with tf.GradientTape() as tape:
        tape.watch(interpolated_images)
        logits = extract_logits(model, interpolated_images, training=False)
        target_logits = logits[:, target_class]

    grads = tape.gradient(target_logits, interpolated_images)
    # Trapezoidal quadrature rule over [0, 1]
    avg_grads = (grads[0] * 0.5 + tf.reduce_sum(grads[1:-1], axis=0) + grads[-1] * 0.5) / float(m_steps)

    integrated_gradients = tf.squeeze(X - baseline) * tf.squeeze(avg_grads)
    heatmap = tf.abs(integrated_gradients)

    max_heat = tf.math.reduce_max(heatmap)
    if max_heat > 0:
        heatmap = heatmap / max_heat

    heatmap_list = heatmap.numpy().tolist()

    if not return_details:
        return heatmap_list

    fx_logit = float(extract_logits(model, X, training=False)[0, target_class])
    f0_logit = float(extract_logits(model, baseline, training=False)[0, target_class])
    logit_delta = fx_logit - f0_logit
    ig_sum = float(tf.reduce_sum(integrated_gradients))
    completeness_error = abs(ig_sum - logit_delta)
    relative_error = completeness_error / max(abs(logit_delta), 1e-8)

    return {
        'heatmap': heatmap_list,
        'raw_attributions': integrated_gradients.numpy(),
        'logit_x': fx_logit,
        'logit_baseline': f0_logit,
        'logit_delta': logit_delta,
        'ig_sum': ig_sum,
        'completeness_error': completeness_error,
        'relative_error': relative_error,
    }


def create_shap_explainer(model, background=None):
    """Build a GradientExplainer attached to the pre-softmax logits model."""
    logits_model = build_logits_model(model)
    if background is None:
        # Fallback for standalone/real-time inference when no training background is supplied
        background = np.zeros((10, 2000, 1), dtype=np.float32)
    else:
        background = np.asarray(background, dtype=np.float32).reshape((-1, 2000, 1))
    return shap.GradientExplainer(logits_model, background)


def compute_shap(
    model,
    X_scaled,
    target_class=1,
    background=None,
    seed=RANDOM_SEED,
    explainer=None,
):
    """
    Computes reproducible SHAP attributions w.r.t. pre-softmax logits using GradientExplainer.
    """
    X = np.asarray(X_scaled, dtype=np.float32).reshape((1, 2000, 1))
    if explainer is None:
        explainer = create_shap_explainer(model, background=background)

    shap_values = explainer.shap_values(X, rseed=int(seed))

    if isinstance(shap_values, list):
        shap_vals = shap_values[target_class]
    else:
        arr = np.asarray(shap_values)
        shap_vals = arr[..., target_class] if arr.ndim > 2 else arr

    heatmap = np.abs(np.squeeze(shap_vals))
    max_heat = np.max(heatmap)
    if max_heat > 0:
        heatmap = heatmap / max_heat

    return heatmap.tolist()


def run_ablation(
    model,
    X_base,
    heatmap,
    target_class,
    original_prediction,
    temperature=None,
    seed=RANDOM_SEED,
):
    """
    Performs perturbation analysis on specific light curve regions using pre-softmax logits
    with backend Temperature Scaling so new_prediction matches the calibrated inference scale.
    """
    if temperature is None:
        temperature = load_calibration_temperature()
    temperature = float(temperature)
    rng = np.random.default_rng(seed)

    results = []

    def run_mask(name, indices):
        X_masked = np.asarray(X_base, dtype=np.float32).copy()
        X_masked[0, indices, 0] = 0.0
        logits = extract_logits(model, tf.convert_to_tensor(X_masked, dtype=tf.float32), training=False)
        probs = tf.nn.softmax(logits / temperature, axis=-1).numpy()[0]
        new_pred = float(probs[target_class])
        confidence_drop = float(original_prediction) - new_pred
        results.append({
            'name': name,
            'new_prediction': new_pred,
            'confidence_drop': confidence_drop,
        })

    # 1. Mask Transit (Centered at 1000, mask 900 to 1100)
    run_mask('Transit Region (Physics)', np.arange(900, 1100))

    # 2. Mask Highlighted (Top 30% hottest XAI points)
    threshold = np.percentile(heatmap, 70)
    highlighted_indices = np.where(np.array(heatmap) >= threshold)[0]
    run_mask('XAI Highlighted Region', highlighted_indices)

    # 3. Mask Pre-Transit (Baseline check, 300 to 500)
    run_mask('Pre-Transit (Baseline)', np.arange(300, 500))

    # 4. Mask Random Region (200 points, deterministic via local RNG)
    random_start = int(rng.integers(0, 700))
    run_mask('Random Background', np.arange(random_start, random_start + 200))

    return results
