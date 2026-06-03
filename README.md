# Forensic AI-Generated Image Detection
A multi-modal pipeline for detecting AI-generated (fake) images using forensic feature engineering, classical machine learning ensembles, and a custom dual-branch convolutional neural network (CNN). The system achieves strong cross-generator generalization without relying on GPU-intensive architectures.
---
## 📌 Overview
The proliferation of AI-generated images from GANs, diffusion models, and other generative architectures poses a serious threat to digital media integrity. This project provides a robust, CPU-friendly framework that:
- Curates a diverse 145k-image dataset spanning multiple generators (Stable Diffusion, StyleGAN3, ProGAN, Midjourney, etc.)
- Extracts a 256‑dimensional forensic feature vector capturing physical sensor‑level traces that AI generators cannot replicate
- Trains both classical ensemble models (XGBoost + LightGBM) and custom dual‑branch CNNs that preserve native resolution and dynamically fuse spatial and frequency‑domain forensic evidence
- Offers comprehensive explainability via SHAP and Grad‑CAM
---
## 📁 Dataset
The dataset is a multi-source collection of approximately 145,000 real and AI-generated images, balanced across two classes:
| Source | Real Images | Fake Images | Generator Type | Resolution |
|--------|------------|------------|----------------|------------|
| CIFAKE | 60,000 | 60,000 | Stable Diffusion v1.4 | 32×32 |
| HybridForensicsNet | 5,000 | 5,000 | ProGAN, StyleGAN3, SDXL, Midjourney | 512×512 |
| StyleGAN3 Faces | 10,000 | 10,000 | StyleGAN3 | 256×256 |
| Human Faces | 5,000 | 4,630 | Mixed GAN | Various |
| FFHQ (thumbnails) | 5,000 | — | Real faces | 128×128 |
| STL-10 | 5,000 | — | Real scenes | 96×96 |
**Preprocessing steps:**
- SHA‑256 deduplication
- Train/test overlap removal
- Manual mislabel correction (keyword scanning of filenames)
- No resizing – images are mirror-padded or divided into non-overlapping 64×64 patches
---
## 🔬 Forensic Feature Engineering (256‑dim vector)
Each image is broken into 64×64 patches. For every patch, six complementary families of forensic features are extracted, yielding 64 values per patch. Aggregation across all patches (mean, std, max, min) produces a **256‑dimensional feature vector per image**.
### The Six Feature Families
| # | Family | Dims | What It Captures |
|---|--------|------|------------------|
| 1 | **FFT radial profile** | 16 | Frequency‑domain fingerprints (GAN grids, diffusion spectral decay) |
| 2 | **Error Level Analysis (ELA)** | 6 | Compression inconsistency across regions |
| 3 | **Noise residual** | 6 | Sensor noise patterns (PRNU, photon shot noise) |
| 4 | **GLCM texture** | 4 | Local texture regularity (contrast, homogeneity, energy, correlation) |
| 5 | **DCT zigzag band energies** | 16 | Block‑level frequency anomalies (8×8 DCT, 8 bands) |
| 6 | **Wavelet subband statistics** | 16 | Multi‑scale texture at two zoom levels and three orientations |
The aggregated 256‑dim vectors are saved in `train_forensic.npz` and `test_forensic.npz`.
---
## 🧠 Custom Dual‑Branch CNN (4‑channel & 2‑channel)
A custom CNN architecture was designed specifically for forensic detection. It processes **64×64 multi‑channel patches** without any downsampling (no pooling), preserving fragile forensic artefacts.
### Channel Configurations
- **4‑channel CNN**: [Grayscale, FFT magnitude, ELA, Noise residual]
- **2‑channel CNN** (ablation): [Grayscale, FFT magnitude] – drops ELA and noise to measure their contribution
### Architecture Highlights
- **Spatial Branch**: processes the grayscale channel (texture, edges, shapes)
- **Frequency Branch**: processes the forensic maps (FFT, ELA, noise)
- **No Pooling Layers**: spatial size is locked at 64×64 throughout the entire network
- **Channel Attention Fusion**: after three convolutional blocks (32→64→128 filters) per branch, a squeeze‑and‑excitation style attention module dynamically weights each channel, learning which forensic signals to trust for a given patch
- **Classification Head**: Global Average Pooling → Dropout(0.4) → Dense(64) → Sigmoid
Both branches use the same `conv_block` consisting of two rounds of Conv2D → BatchNorm → ReLU.
---
## 📈 Classical Models
Two gradient‑boosting classifiers were trained on the 256‑dimensional forensic vectors:
- **XGBoost** — level‑wise tree growth, strong regularisation
- **LightGBM** — leaf‑wise tree growth, faster and more sensitive to subtle patterns
Hyperparameters were tuned with **Optuna** (50 trials, TPE sampler, 5‑fold cross‑validation). The best configurations were combined into a **soft‑voting ensemble** with learned weights (also tuned via Optuna).
---
## 📊 Evaluation Metrics
All models were evaluated on a held‑out test set using a comprehensive suite of metrics:
- **Accuracy** – overall correctness
- **Precision** – trustworthiness of “FAKE” predictions
- **Recall** – how many actual fakes were caught
- **F1 Score** – harmonic balance of precision and recall
- **ROC‑AUC** – class separability regardless of threshold
- **PR‑AUC** – precision‑recall area (honest with class imbalance)
- **MCC** (Matthews Correlation Coefficient) – all‑in‑one fairness check
- **Brier Score** – probability calibration
- **Log Loss** – penalty for confident mistakes
- **Equal Error Rate (EER)** – biometric‑standard balance point
---
## 🏆 Results
| Model | Accuracy | Precision | Recall | F1 | ROC‑AUC | PR‑AUC | MCC | Level |
|-------|----------|-----------|--------|----|---------|--------|-----|-------|
| **XGBoost** | 0.8924 | 0.8771 | 0.9184 | 0.8973 | 0.9593 | 0.9590 | 0.7853 | Image |
| **Voting Ensemble** | 0.8946 | 0.8790 | 0.9208 | 0.8994 | 0.9604 | 0.9602 | 0.7897 | Image |
| **2‑Channel CNN** | 0.9109 | 0.8988 | 0.9741 | 0.9350 | 0.9639 | 0.9789 | 0.8009 | Patch |
| **4‑Channel CNN** | 0.9201 | 0.9365 | 0.9424 | 0.9394 | 0.9738 | 0.9851 | 0.8223 | Patch |
*CNN metrics are patch‑level. Image‑level aggregation (averaging patch probabilities) further improves reliability.*
---
## 🔍 Explainability
- **SHAP** (TreeExplainer) – reveals which of the 256 forensic features most influenced a prediction. Noise residual and FFT features consistently rank highest.
- **Grad‑CAM** – produces heatmaps overlaid on patches, showing exactly where the CNN focused when making a “FAKE” decision. Hot regions align with ELA inconsistencies and noise anomalies.
---
## 📂 Project Structure
```
.
├── data/ # Cleaned, labeled training & test images
├── forensic_features/ # train_forensic.npz, test_forensic.npz
├── tfrecords_4ch/ # TFRecord shards for CNN training
├── models/ # Trained .keras, .pkl, .joblib files
├── checkpoints/ # Epoch checkpoints for CNN training
├── metrics/ # JSON metrics, classification reports, plots
├── scripts/
│ ├── feature_extraction.py
│ ├── build_tfrecords.py
│ ├── train_xgboost.py
│ ├── train_ensemble.py
│ ├── train_cnn_4ch.py
│ └── train_cnn_2ch.py
└── README.md
```
---
## 🛠 Requirements
- Python 3.10+
- TensorFlow 2.15
- XGBoost 2.0+, LightGBM 4.1+
- scikit‑learn, OpenCV, SciPy, scikit‑image, PyWavelets, Optuna
- Plotly, Kaleido (for publication‑quality figures)
---
## 🚀 Usage
### 1. Extract forensic features
```bash
python scripts/feature_extraction.py
```
Produces `train_forensic.npz` and `test_forensic.npz`.
### 2. Build TFRecord shards for CNN
```bash
python scripts/build_tfrecords.py
```
Creates `tfrecords_4ch/` with training and test shards.
### 3. Train classical models
```bash
python scripts/train_xgboost.py # Train XGBoost
python scripts/train_ensemble.py # Train Voting Ensemble
```
### 4. Train CNN models
```bash
python scripts/train_cnn_4ch.py # 4‑channel dual‑branch CNN
python scripts/train_cnn_2ch.py # 2‑channel ablation CNN
```
### 5. Evaluate & generate plots
```bash
python scripts/evaluate_all_models.py # Computes all metrics and saves comparative plots
```
---
## 👤 Author
Summer Khan — semester project, 2025.
---
## 📜 License
This project is released under the MIT License.