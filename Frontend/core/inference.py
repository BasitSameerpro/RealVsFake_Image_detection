import pickle
import joblib
import numpy as np
import tensorflow as tf
import streamlit as st
from PIL import Image
from core.preprocessing import extract_forensic_features, extract_cnn_patches, extract_2ch_patches

@st.cache_resource
def load_classical_model(path: str):
    """Loads a model from a pickle or joblib file."""
    if path.endswith('.joblib'):
        return joblib.load(path)
    else:
        with open(path, 'rb') as f:
            return pickle.load(f)

@st.cache_resource
def load_cnn_model(path: str):
    """Loads a Keras model."""
    return tf.keras.models.load_model(path)

import xgboost as xgb

def aggregate_probabilities(patch_probs, agg_strategy: str) -> float:
    n = len(patch_probs)
    if n == 0:
        return 0.0
    sorted_probs = np.sort(patch_probs)
    
    if agg_strategy == "Average (Global)":
        return float(np.mean(patch_probs))
    elif agg_strategy == "Max (Local)":
        return float(np.max(patch_probs))
    elif agg_strategy == "Top-10% Average":
        k = max(1, int(np.ceil(n * 0.1)))
        return float(np.mean(sorted_probs[-k:]))
    elif agg_strategy == "Top-20% Average":
        k = max(1, int(np.ceil(n * 0.2)))
        return float(np.mean(sorted_probs[-k:]))
    else:  # Default: "Top-3 Average"
        k = min(n, 3)
        return float(np.mean(sorted_probs[-k:]))

def predict_classical(model, pil_img: Image.Image, agg_strategy: str = "Top-3 Average") -> dict:
    # 1. Extract raw patch features (N, 64)
    per_patch = extract_forensic_features(pil_img, return_patches=True)
    if per_patch is None or len(per_patch) == 0:
        raise ValueError("Forensic feature extraction failed.")

    # Calculate standard aggregated features (for SHAP/metadata compatibility)
    features = np.concatenate([
        per_patch.mean(axis=0),
        per_patch.std(axis=0),
        per_patch.max(axis=0),
        per_patch.min(axis=0)
    ]).astype(np.float32)

    n_patches = per_patch.shape[0]

    if n_patches == 1:
        # Single patch (e.g. 32x32 image) -> construct one 256-dim vector directly
        feat = per_patch[0]
        single_vector = np.concatenate([feat, np.zeros(64, dtype=np.float32), feat, feat])
        
        if isinstance(model, xgb.Booster):
            dmatrix = xgb.DMatrix(single_vector.reshape(1, -1))
            proba_ai = float(model.predict(dmatrix)[0])
        else:
            proba_ai = float(model.predict_proba([single_vector])[0, 1])
    else:
        # Multi-patch (large image) -> run inference on EACH patch mimicking the 32x32 single-patch training structure
        patch_vectors = np.zeros((n_patches, 256), dtype=np.float32)
        for i in range(n_patches):
            feat = per_patch[i]
            patch_vectors[i] = np.concatenate([feat, np.zeros(64, dtype=np.float32), feat, feat])
            
        if isinstance(model, xgb.Booster):
            dmatrix = xgb.DMatrix(patch_vectors)
            patch_probs = model.predict(dmatrix)
        else:
            patch_probs = model.predict_proba(patch_vectors)[:, 1]
            
        proba_ai = aggregate_probabilities(patch_probs, agg_strategy)

    proba_real = 1.0 - proba_ai

    return {
        "p_ai": proba_ai,
        "p_real": proba_real,
        "features": features,
    }

def predict_cnn(model, pil_img: Image.Image, agg_strategy: str = "Top-3 Average") -> dict:
    # Auto‑detect expected channel count from the model's input layer
    expected_channels = model.input_shape[-1]

    if expected_channels == 4:
        patches = extract_cnn_patches(pil_img)
    elif expected_channels == 2:
        patches = extract_2ch_patches(pil_img)
    else:
        raise ValueError(f"Unsupported CNN input channels: {expected_channels}")

    if len(patches) == 0:
        raise ValueError("No valid patches extracted.")

    patch_probs = model.predict(patches, verbose=0).flatten()
    
    proba_ai = aggregate_probabilities(patch_probs, agg_strategy)
    proba_real = 1.0 - proba_ai
    
    return {
        "p_ai": proba_ai,
        "p_real": proba_real,
        "patches": patches,
        "patch_probs": patch_probs,
    }

def run_inference(model_key: str, pil_img: Image.Image, agg_strategy: str = "Top-3 Average"):
    import os
    from core.model_registry import get_model_meta
    meta = get_model_meta(model_key)
    input_type = meta["input_type"]
    
    # Resolve the weight file path absolutely relative to the Frontend directory
    frontend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(frontend_dir, meta["weights_path"])

    if input_type == "forensic":
        model = load_classical_model(path)
        result = predict_classical(model, pil_img, agg_strategy)
    elif input_type == "cnn_patches":
        model = load_cnn_model(path)
        result = predict_cnn(model, pil_img, agg_strategy)
    else:
        raise NotImplementedError

    result["model"] = model
    result["meta"] = meta
    return result