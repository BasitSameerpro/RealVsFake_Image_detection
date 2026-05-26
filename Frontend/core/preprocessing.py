"""
preprocess.py – inference preprocessing exactly matching the training pipeline.
DO NOT "fix" the bugs – the models were trained on these exact representations.
"""

import numpy as np
import cv2
from scipy.fftpack import fft2, fftshift, dct
from scipy.ndimage import gaussian_filter
from skimage.feature import graycomatrix, graycoprops
import pywt

# ========== CONFIG (same as training) ==========
PATCH_SIZE = 32
STRIDE = 32
FFT_BINS = 16
NOISE_SIGMA = 1.0
DCT_BLOCK_SIZE = 8
WAVELET = 'db2'
WAVELET_LEVEL = 2

# ---------- 4‑channel helpers (exact copy of training) ----------
def mirror_to_64(img_np):
    """Pad a grayscale image to exactly 64×64 using edge mirroring."""
    h, w = img_np.shape[:2]
    if h == 64 and w == 64:
        return img_np
    pad_h = max(0, 64 - h)
    pad_w = max(0, 64 - w)
    padded = np.pad(img_np, ((0, pad_h), (0, pad_w)), mode="symmetric")
    return padded[:64, :64]

def fft_magnitude(gray_patch):
    ch = gray_patch.astype(np.float32) / 255.0
    f = np.fft.fft2(ch)
    mag = np.abs(np.fft.fftshift(f))
    mag_log = np.log1p(mag)
    mn, mx = mag_log.min(), mag_log.max()
    if mx > mn:
        mag_log = (mag_log - mn) / (mx - mn)
    return (mag_log * 255).astype(np.uint8)

def fast_ela(gray_patch):
    small = cv2.resize(gray_patch, (32, 32), interpolation=cv2.INTER_LINEAR)
    enlarged = cv2.resize(small, (64, 64), interpolation=cv2.INTER_LINEAR)
    ela = np.abs(gray_patch.astype(np.float32) - enlarged.astype(np.float32))
    mn, mx = ela.min(), ela.max()
    if mx > mn:
        ela = (ela - mn) / (mx - mn) * 255
    return ela.astype(np.uint8)

def noise_residual(gray_patch):
    blurred = gaussian_filter(gray_patch.astype(np.float32), sigma=1.0)
    residual = gray_patch.astype(np.float32) - blurred
    mn, mx = residual.min(), residual.max()
    if mx > mn:
        residual = (residual - mn) / (mx - mn) * 255
    return residual.astype(np.uint8)

# ---------- Original DCT zigzag (buggy, but matches training) ----------
def dct_zigzag_band_energies(gray_patch):
    h, w = gray_patch.shape
    band_sums = [[] for _ in range(8)]
    zigzag = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,
              27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,
              44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
    band_of_zigzag = np.zeros(64, dtype=int)
    b = 0
    row = 0
    while b < 8:
        start = row*(row+1)//2
        end = (row+1)*(row+2)//2
        for i in range(start, min(end,64)):
            band_of_zigzag[zigzag[i]] = b
        row += 1
        b += 1
    for y in range(0, h - DCT_BLOCK_SIZE + 1, DCT_BLOCK_SIZE):
        for x in range(0, w - DCT_BLOCK_SIZE + 1, DCT_BLOCK_SIZE):
            block = gray_patch[y:y+DCT_BLOCK_SIZE, x:x+DCT_BLOCK_SIZE].astype(np.float32)
            dct_block = dct(dct(block.T, norm='ortho').T, norm='ortho')
            for b in range(8):
                indices = [i for i in range(1,64) if band_of_zigzag[i] == b]
                band_sums[b].append(sum(dct_block.flat[i]**2 for i in indices))
    features = []
    for b in range(8):
        if band_sums[b]:
            features.append(np.mean(band_sums[b]))
            features.append(np.std(band_sums[b]))
        else:
            features.extend([0.0, 0.0])
    return np.array(features, dtype=np.float32)

# ================== PUBLIC API ==================

def extract_cnn_patches(pil_img):
    """
    Returns (N, 64, 64, 4) float32 in [0,1].
    Extracts 32x32 patches and mirrors them to 64x64 to match the 
    mirrored symmetry training distribution of the 85% 32x32 dataset.
    """
    gray = np.array(pil_img.convert('L'))   # uint8
    h, w = gray.shape

    if h <= 32 or w <= 32:
        patch64 = mirror_to_64(gray)
        combined = np.stack([patch64, fft_magnitude(patch64),
                             fast_ela(patch64), noise_residual(patch64)], axis=-1)
        return np.array([combined.astype(np.float32) / 255.0], dtype=np.float32)

    # Slide 32x32 window, then mirror each to 64x64
    patches = []
    for y in range(0, h - 31, 32):
        for x in range(0, w - 31, 32):
            patch32 = gray[y:y+32, x:x+32]
            patch64 = mirror_to_64(patch32)
            combined = np.stack([patch64, fft_magnitude(patch64),
                                 fast_ela(patch64), noise_residual(patch64)], axis=-1)
            patches.append(combined.astype(np.float32) / 255.0)

    if not patches:
        patch64 = mirror_to_64(gray)
        combined = np.stack([patch64, fft_magnitude(patch64),
                             fast_ela(patch64), noise_residual(patch64)], axis=-1)
        return np.array([combined.astype(np.float32) / 255.0], dtype=np.float32)
        
    return np.array(patches, dtype=np.float32)


def extract_2ch_patches(pil_img):
    """
    Returns (N, 64, 64, 2) float32 in [0,1] – Gray + FFT only.
    Built from the exact same 4‑channel extraction, then slicing
    the first two channels to match the 2ch model's input.
    """
    patches_4ch = extract_cnn_patches(pil_img)          # (N,64,64,4)
    return patches_4ch[..., :2]
def extract_forensic_features(pil_img, return_patches=False):
    """
    EXACT replica of the 256‑dim forensic vector used for XGBoost/Ensemble.
    Wavelet features are intentionally ALL ZEROS, matching the training data.
    """
    img_rgb = np.array(pil_img.convert('RGB'))
    h, w = img_rgb.shape[:2]

    # ---- Patch extraction (identical) ----
    if h < PATCH_SIZE or w < PATCH_SIZE:
        patches = np.expand_dims(img_rgb, axis=0)
    else:
        patches_list = []
        for y in range(0, h - PATCH_SIZE + 1, STRIDE):
            for x in range(0, w - PATCH_SIZE + 1, STRIDE):
                patches_list.append(img_rgb[y:y+PATCH_SIZE, x:x+PATCH_SIZE])
        patches = np.stack(patches_list, axis=0)

    n_patches, H, W, _ = patches.shape
    patches_f = patches.astype(np.float32) / 255.0

    weights = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32)
    gray_float = np.dot(patches_f[..., :3], weights)
    gray_uint8 = (gray_float * 255).astype(np.uint8)

    # --- FFT radial profile ---
    f = fft2(gray_float, axes=(1,2))
    fshift = fftshift(f, axes=(1,2))
    mag = np.abs(fshift)
    cy, cx = H // 2, W // 2
    y, x = np.indices((H, W))
    r = np.sqrt((y - cy)**2 + (x - cx)**2)
    max_r = np.sqrt(cy**2 + cx**2)
    bin_edges = np.linspace(0, max_r, FFT_BINS + 1)
    fft_feats = np.zeros((n_patches, FFT_BINS), dtype=np.float32)
    mag_flat = mag.reshape(n_patches, -1)
    for i in range(FFT_BINS):
        mask = ((r >= bin_edges[i]) & (r < bin_edges[i+1])).ravel()
        if mask.any():
            fft_feats[:, i] = mag_flat[:, mask].mean(axis=1)

    # --- Noise residual ---
    blurred = np.stack([gaussian_filter(patches_f[:,:,:,c], sigma=(0, NOISE_SIGMA, NOISE_SIGMA))
                        for c in range(3)], axis=-1)
    residual = patches_f - blurred
    res_mean = residual.mean(axis=(1, 2))
    res_std  = residual.std(axis=(1, 2))

    # --- ELA (patch-by-patch to avoid OpenCV channel limits) ---
    ela_diff = np.zeros_like(patches_f)
    small_h, small_w = max(1, H//2), max(1, W//2)
    for i in range(n_patches):
        patch = patches_f[i]
        small = cv2.resize(patch, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        enlarged = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        ela_diff[i] = np.abs(patch - enlarged)
    ela_mean = ela_diff.mean(axis=(1,2))
    ela_std  = ela_diff.std(axis=(1,2))

    # --- Texture, DCT, Wavelet (per patch) ---
    texture_feats = np.zeros((n_patches, 4), dtype=np.float32)
    dct_feats     = np.zeros((n_patches, 16), dtype=np.float32)
    wav_feats     = np.zeros((n_patches, 16), dtype=np.float32)   # 16 zeros – matches training

    for i in range(n_patches):
        gray = gray_uint8[i]

        # GLCM
        glcm = graycomatrix(gray, distances=[1], angles=[0],
                            levels=256, symmetric=True, normed=True)
        texture_feats[i] = [graycoprops(glcm, p)[0,0] for p in
                            ['contrast','homogeneity','energy','correlation']]

        # DCT (buggy but original)
        if H >= DCT_BLOCK_SIZE and W >= DCT_BLOCK_SIZE:
            dct_feats[i] = dct_zigzag_band_energies(gray)

        # WAVELET – intentionally left as zeros because training had all zeros
        # (the original script's wav_feats[i] = feat always threw ValueError,
        #  so the except block kept the zero array).

    # --- Concatenate per‑patch → (N, 64) ---
    per_patch = np.concatenate([fft_feats, ela_mean, ela_std,
                                res_mean, res_std, texture_feats,
                                dct_feats, wav_feats], axis=1)

    if return_patches:
        return per_patch

    # --- Aggregate (mean, std, max, min) → (256,) ---
    mean_feat = per_patch.mean(axis=0)
    std_feat  = per_patch.std(axis=0)
    max_feat  = per_patch.max(axis=0)
    min_feat  = per_patch.min(axis=0)

    return np.concatenate([mean_feat, std_feat, max_feat, min_feat]).astype(np.float32)