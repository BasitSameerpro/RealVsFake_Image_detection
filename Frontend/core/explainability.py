import numpy as np
import cv2
import tensorflow as tf
import shap
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Robust Grad‑CAM – automatic detection with fallbacks
# ------------------------------------------------------------------

def find_last_conv_layer(model):
    """Return the name of the last Conv2D layer in the model."""
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None

def get_gradcam_heatmap(model, patch_array, last_conv_name=None):
    # 1. Try automatic detection
    if last_conv_name is None:
        last_conv_name = find_last_conv_layer(model)

    # 2. Fallback to known names in your architecture
    if last_conv_name is None:
        for fallback in ["freq3_conv2", "spatial3_conv2", "fusion_multiply"]:
            try:
                _ = model.get_layer(fallback)
                last_conv_name = fallback
                break
            except ValueError:
                continue

    if last_conv_name is None:
        raise ValueError("Could not find a valid Grad‑CAM target layer in the model.")

    # Build the gradient model
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(np.expand_dims(patch_array, 0))
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]
        # Works for single binary output (shape: (1,1))
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)

    # Global-average-pool the gradients
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the channels
    conv_outputs = conv_outputs[0]                # remove batch dim
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # ReLU and normalize using TF operations, then convert to numpy
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()

def generate_gradcam_overlay(model, pil_image, patches, patch_probs, model_key=None):
    """
    Returns (overlay_image, probability) for the most suspicious patch.
    overlay_image is a uint8 RGB image.
    """
    if len(patches) == 0:
        return None, None

    # Choose the patch with the highest "fake" probability
    idx = np.argmax(patch_probs)
    target_patch = patches[idx]
    target_prob  = patch_probs[idx]

    try:
        heatmap = get_gradcam_heatmap(model, target_patch)
    except Exception as e:
        print(f"Heatmap error: {e}")
        return None, None

    # Prepare the display patch (take only the first 3 channels, scale to 0‑255)
    display_patch = (target_patch[:, :, :3] * 255).astype(np.uint8)

    # Resize heatmap to match patch size
    heatmap_resized = cv2.resize(heatmap, (display_patch.shape[1], display_patch.shape[0]))

    # Apply Inferno colourmap
    heatmap_color = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend heatmap and original patch
    overlay = cv2.addWeighted(display_patch, 0.5, heatmap_color, 0.5, 0)
    return overlay, target_prob

def test_gradcam(model, test_dataset):
    """
    Run a quick test to verify Grad‑CAM works.
    test_dataset should yield (patches, labels) batches.
    """
    for images, _ in test_dataset.take(1):
        patch = images[0].numpy()
        print(f"Testing on patch shape {patch.shape}")
        heatmap = get_gradcam_heatmap(model, patch)
        print(f"Heatmap shape: {heatmap.shape}, max value: {heatmap.max():.4f}")
        break

# ------------------------------------------------------------------
# SHAP for classical models (unchanged)
# ------------------------------------------------------------------
def get_forensic_feature_names():
    # Base 64 features
    base_names = []
    # FFT
    for i in range(16):
        base_names.append(f"FFT Radial Bin {i}")
    # ELA
    for c in ["R", "G", "B"]:
        base_names.append(f"ELA Mean {c}")
    for c in ["R", "G", "B"]:
        base_names.append(f"ELA Std {c}")
    # Noise Residual
    for c in ["R", "G", "B"]:
        base_names.append(f"Residual Mean {c}")
    for c in ["R", "G", "B"]:
        base_names.append(f"Residual Std {c}")
    # Texture (GLCM)
    base_names.extend(["GLCM Contrast", "GLCM Homogeneity", "GLCM Energy", "GLCM Correlation"])
    # DCT
    for b in range(8):
        base_names.append(f"DCT Band {b} Mean")
        base_names.append(f"DCT Band {b} Std")
    # Wavelet
    for i in range(16):
        base_names.append(f"Wavelet Coeff {i}")
        
    # Now the 256 features are: mean, std, max, min of the 64 features
    all_names = []
    for stat in ["Mean", "Std", "Max", "Min"]:
        for name in base_names:
            all_names.append(f"{stat}({name})")
    return all_names

def shap_explanation_classical(model, features, max_display=10):
    def extract_class_1_shap(shap_vals):
        if isinstance(shap_vals, (list, tuple)):
            if len(shap_vals) >= 2:
                return shap_vals[1]
            elif len(shap_vals) == 1:
                return shap_vals[0]
        return shap_vals

    if type(model).__name__ == "VotingClassifier" or hasattr(model, "estimators_"):
        # Weighted average SHAP values across constituent estimators
        estimators = model.estimators_
        weights = getattr(model, "weights", None)
        if weights is None:
            weights = [1.0] * len(estimators)
        total_weight = sum(weights)
        norm_weights = [w / total_weight for w in weights]
        
        avg_sv = None
        for est, w in zip(estimators, norm_weights):
            explainer = shap.TreeExplainer(est)
            val = explainer.shap_values(features.reshape(1, -1))
            val = extract_class_1_shap(val)
            if avg_sv is None:
                avg_sv = np.zeros_like(val)
            avg_sv += val * w
        sv = avg_sv
    else:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(features.reshape(1, -1))
        sv = extract_class_1_shap(shap_vals)

    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Generate feature names that match training vector indices
    feature_names = get_forensic_feature_names()
    if len(feature_names) != features.shape[0]:
        # Fallback if dimensions mismatch for some reason
        feature_names = [f"F{i}" for i in range(features.shape[0])]

    shap.summary_plot(
        sv, features.reshape(1, -1),
        feature_names=feature_names,
        show=False, plot_type="bar", max_display=max_display,
    )
    
    # Dark theme styling adjustments
    fig.patch.set_facecolor('#07080a')
    ax.set_facecolor('#07080a')
    
    # Force the bars to be white with subtle borders
    for patch in ax.patches:
        patch.set_facecolor('#FFFFFF')
        patch.set_edgecolor((1.0, 1.0, 1.0, 0.25))
        patch.set_linewidth(1.0)
        patch.set_alpha(0.9)
        
    ax.tick_params(colors='#8E95A5', labelsize=9)
    ax.xaxis.label.set_color('#ECEFF4')
    ax.yaxis.label.set_color('#ECEFF4')
    
    # Mute/hide spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.08))
    ax.spines['left'].set_color((1.0, 1.0, 1.0, 0.08))
    
    # Add subtle vertical grid lines to guide the eye
    ax.grid(True, which='both', axis='x', color=(1.0, 1.0, 1.0, 0.05), linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)
    
    plt.tight_layout()
    return fig