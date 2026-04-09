"""
detect_anomaly.py  —  Inference / post-processing pipeline
Improvements over baseline:
  1. Error map is the COMBINED channel: weighted mean of MAE + SSIM local error
  2. Error map is upscaled back to ORIGINAL image resolution before bbox extraction
  3. Adaptive thresholding uses percentile (p95) instead of mean+3σ  (more robust)
  4. Morphological operations tuned per defect type
  5. Bounding boxes are clamped and validated before saving
  6. Debug outputs are optional (--debug flag)
"""

import os
import cv2
import json
import torch
import numpy as np
import argparse
import torch.nn.functional as F

from train_autoencoder import Autoencoder, SSIMLoss


# ──────────────────────────────────────────────
# GLOBALS
# ──────────────────────────────────────────────
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CROP_SIZE = 256

_model   = None
_ssim_fn = None


def load_model(weights_path: str = "models/autoencoder.pth",
               use_memory  = True,
               num_memory_slots = 100) -> Autoencoder:
    global _model, _ssim_fn
    m = Autoencoder(use_memory=use_memory).to(DEVICE)
    m.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    m.eval()
    _model   = m
    _ssim_fn = SSIMLoss().to(DEVICE)
    print(f"Loaded weights from {weights_path}")
    return m


# ──────────────────────────────────────────────
# PRE / POST PROCESSING
# ──────────────────────────────────────────────
def preprocess(image_bgr: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
    """Returns (tensor [1,3,256,256], resized_rgb float32 [256,256,3])"""
    rgb  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (CROP_SIZE, CROP_SIZE)).astype(np.float32) / 255.0
    tensor  = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    return tensor, resized


def _ssim_error_map(orig: np.ndarray, recon: np.ndarray) -> np.ndarray:
    """
    Local SSIM error per pixel (1 - ssim_val).
    Uses small 11×11 Gaussian window, returned as float32 in [0,1].
    """
    err = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    for c in range(3):
        o = orig[:, :, c].astype(np.float64)
        r = recon[:, :, c].astype(np.float64)
        mu_o  = cv2.GaussianBlur(o, (11, 11), 1.5)
        mu_r  = cv2.GaussianBlur(r, (11, 11), 1.5)
        sig_o = cv2.GaussianBlur(o*o, (11, 11), 1.5) - mu_o**2
        sig_r = cv2.GaussianBlur(r*r, (11, 11), 1.5) - mu_r**2
        sig_or= cv2.GaussianBlur(o*r, (11, 11), 1.5) - mu_o*mu_r
        C1, C2 = (0.01*255)**2, (0.03*255)**2
        ssim_map = ((2*mu_o*mu_r + C1)*(2*sig_or + C2)) / \
                   ((mu_o**2 + mu_r**2 + C1)*(sig_o + sig_r + C2) + 1e-8)
        err += (1.0 - ssim_map.astype(np.float32))
    return err / 3.0   # average over channels


def get_error_map(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        combined_error  float32 [256,256]  — fused MAE + SSIM error (0–1 scale)
        recon_vis       uint8   [256,256,3] — reconstruction for debug
    """
    tensor, orig_rgb = preprocess(image_bgr)

    with torch.no_grad():
        recon = _model(tensor)

    recon_np = recon.squeeze().permute(1, 2, 0).cpu().numpy()   # [256,256,3]

    # ── MAE component ──
    orig_gray  = cv2.cvtColor((orig_rgb*255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
    recon_gray = cv2.cvtColor((recon_np*255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0

    mae = np.abs(orig_gray - recon_gray).astype(np.float32)

    # ── SSIM component ──
    ssim_err = _ssim_error_map(orig_rgb, recon_np)

    # ── EDGE component ── (ADD THIS BLOCK HERE)

    orig_gray_uint8  = cv2.cvtColor((orig_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    recon_gray_uint8 = cv2.cvtColor((recon_np * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    edge_orig  = cv2.Canny(orig_gray_uint8, 50, 150) / 255.0
    edge_recon = cv2.Canny(recon_gray_uint8, 50, 150) / 255.0

    edge_error = np.abs(edge_orig - edge_recon).astype(np.float32)

    # optional smoothing
    edge_error = cv2.GaussianBlur(edge_error, (3,3), 0)


    # ── Fused (SSIM tends to be larger in scale, normalise first) ──
    mae_n = mae / (mae.max() + 1e-8)
    ssim_n   = ssim_err / (ssim_err.max() + 1e-8)
    combined = 0.6 * mae_n + 0.2 * ssim_n + 0.2 * edge_error

    # Light blur to suppress pixel-level noise
    combined = cv2.GaussianBlur(combined, (5, 5), 0)

    recon_vis = (recon_np * 255).astype(np.uint8)
    return combined, recon_vis


# ──────────────────────────────────────────────
# BBOX EXTRACTION
# ──────────────────────────────────────────────
def get_bboxes(
    error_map: np.ndarray,         # [256,256] float, approx 0-1
    orig_h:    int,
    orig_w:    int,
    percentile_thresh: float = 95, # use p95 rather than mean+3σ
    min_area_frac:     float = 0.001,  # 0.1% of image area
) -> list[list[int]]:
    """
    Returns list of [x_min, y_min, x_max, y_max] in ORIGINAL image pixel coords.
    """
    # ── Adaptive percentile threshold ──
    threshold = np.percentile(error_map, percentile_thresh)

    # Hard floor: prevent detections in very-clean frames
    threshold = max(threshold, 0.16)

    if error_map.max() < 0.16:
        return []

    mask = (error_map > threshold).astype(np.uint8) * 255

    # ── Morphology ──
    k_close = np.ones((9, 9),  np.uint8)   # bridge nearby damage regions
    k_open  = np.ones((5, 5),  np.uint8)   # remove tiny speckle
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_px  = int(CROP_SIZE * CROP_SIZE * min_area_frac)   # ~655 px at 256²
    scale_x = orig_w / CROP_SIZE
    scale_y = orig_h / CROP_SIZE
    boxes   = []

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < min_px:
            continue

        # Scale back to original image resolution
        x1 = int(x * scale_x)
        y1 = int(y * scale_y)
        x2 = int((x + bw) * scale_x)
        y2 = int((y + bh) * scale_y)

        # Clamp to image bounds
        x1 = max(0, x1);  y1 = max(0, y1)
        x2 = min(orig_w, x2); y2 = min(orig_h, y2)

        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])

    return boxes


# ──────────────────────────────────────────────
# PROCESS SINGLE IMAGE
# ──────────────────────────────────────────────
def process_image(
    image_path: str,
    output_dir: str,
    debug:      bool = False,
) -> dict:
    img = cv2.imread(image_path)
    if img is None:
        raise IOError(f"Cannot read: {image_path}")

    orig_h, orig_w = img.shape[:2]
    error_map, recon_vis = get_error_map(img)
    boxes = get_bboxes(error_map, orig_h, orig_w)

    # ── Annotated image ──
    vis = img.copy()
    for box in boxes:
        x1, y1, x2, y2 = box
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

    stem = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, f"{stem}.jpg"), vis)

    # ── JSON ──
    detection_data = {
        str(i + 1): {"bbox_coordinates": b}
        for i, b in enumerate(boxes)
    }
    with open(os.path.join(output_dir, f"{stem}.json"), "w") as fh:
        json.dump(detection_data, fh, indent=2)

    # ── Debug outputs ──
    if debug:
        debug_dir = os.path.join(output_dir, "_debug")
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, f"{stem}_error.png"),
                    (error_map * 255).clip(0, 255).astype(np.uint8))
        mask_debug = (error_map > np.percentile(error_map, 95)).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(debug_dir, f"{stem}_mask.png"), mask_debug)
        cv2.imwrite(os.path.join(debug_dir, f"{stem}_recon.jpg"),
                    cv2.cvtColor(recon_vis, cv2.COLOR_RGB2BGR))

    print(f"  {stem}.jpg → {len(boxes)} detection(s)")
    return detection_data


# ──────────────────────────────────────────────
# BATCH RUN
# ──────────────────────────────────────────────
def run(image_dir: str, output_dir: str, debug: bool = False):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted([
        os.path.join(image_dir, f)
        for f in os.listdir(image_dir)
        if os.path.splitext(f)[1].lower() in exts
    ])
    if not files:
        print(f"No images found in {image_dir}")
        return

    print(f"Processing {len(files)} images...")
    for path in files:
        try:
            process_image(path, output_dir, debug=debug)
        except Exception as e:
            print(f"  ERROR on {path}: {e}")
    print(f"\nDone. Results saved to {output_dir}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
# =========================
# MAIN (NO CLI REQUIRED)
# =========================
if __name__ == "__main__":

    # 🔥 DEFAULT PATHS (you can change here if needed)
    IMAGE_DIR  = "dataset/belt_crops/val"
    OUTPUT_DIR = "outputs"
    WEIGHTS    = "models/autoencoder.pth"

    USE_MEMORY = True
    MEMORY_SLOTS = 100
    DEBUG = True   # set False if you don't want debug images

    # load model
    load_model(
        WEIGHTS,
        use_memory=USE_MEMORY,
        num_memory_slots=MEMORY_SLOTS
    )

    # run detection
    run(
        IMAGE_DIR,
        OUTPUT_DIR,
        debug=DEBUG
    )