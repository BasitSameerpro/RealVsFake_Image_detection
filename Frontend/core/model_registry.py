MODEL_REGISTRY = {
    "xgboost": {
        "display_name": "XGBoost  [Forensic]",
        "type":         "Classical ML",
        "params":       "~0.5 M",
        "xai_method":   "SHAP",
        "weights_path": "models/xgboost_final.pkl",
        "input_type":   "forensic",
    },
    "ensemble": {
        "display_name": "Ensemble  [XGB+LGBM]",
        "type":         "Classical ML",
        "params":       "0.8 M",
        "xai_method":   "SHAP",
        "weights_path": "models/voting_ensemble.joblib",
        "input_type":   "forensic",
    },
    "cnn_4ch": {
        "display_name": "4‑Channel CNN  [Dual‑Branch]",
        "type":         "Deep CNN",
        "params":       "1.2 M",
        "xai_method":   "GradCAM",
        "weights_path": "models/best_model_4ch.keras",
        "input_type":   "cnn_patches",
    },
    "cnn_2ch": {
        "display_name": "2‑Channel CNN  [Gray+FFT]",
        "type":         "Deep CNN",
        "params":       "0.8 M",
        "xai_method":   "GradCAM",
        "weights_path": "models/best_model_2ch.keras",
        "input_type":   "cnn_patches",
    },
    # Placeholder for future distilled student – uncomment when available
    # "distilled_student": {
    #     "display_name": "Distilled Student  [CNN]",
    #     "type":         "Deep CNN",
    #     "params":       "1.2 M",
    #     "xai_method":   "GradCAM",
    #     "weights_path": "models/student_best.keras",
    #     "input_type":   "cnn_patches",
    # },
}

def get_model_meta(model_key: str) -> dict:
    return MODEL_REGISTRY[model_key]