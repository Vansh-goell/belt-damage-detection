import os
import cv2
import torch
import numpy as np
import json

from train_autoencoder import Autoencoder as RGBModel
from train_autoencoder_gray import Autoencoder as GrayModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# LOAD BOTH MODELS
# -------------------------------
rgb_model = RGBModel().to(DEVICE)
rgb_model.load_state_dict(torch.load("models/autoencoder.pth", map_location=DEVICE))
rgb_model.eval()

gray_model = GrayModel().to(DEVICE)
gray_model.load_state_dict(torch.load("models/autoencoder_gray.pth", map_location=DEVICE))
gray_model.eval()


# -------------------------------
# PREPROCESS
# -------------------------------
def preprocess_rgb(img):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (256,256)).astype(np.float32)/255.0
    tensor = torch.tensor(rgb).permute(2,0,1).unsqueeze(0).to(DEVICE)
    return tensor, rgb

def preprocess_gray(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256,256)).astype(np.float32)/255.0
    tensor = torch.tensor(gray).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return tensor, gray


# -------------------------------
# ERROR MAPS
# -------------------------------
def get_rgb_error(img):
    inp, rgb = preprocess_rgb(img)

    with torch.no_grad():
        recon = rgb_model(inp)

    recon_np = recon.squeeze().permute(1,2,0).cpu().numpy()

    error = np.abs(rgb - recon_np).mean(axis=2)
    error = error / (error.max() + 1e-8)
    return cv2.GaussianBlur(error, (5,5), 0)


def get_gray_error(img):
    inp, gray = preprocess_gray(img)

    with torch.no_grad():
        recon = gray_model(inp)

    recon_np = recon.squeeze().cpu().numpy()

    error = np.abs(gray - recon_np)
    error = error / (error.max() + 1e-8)
    return cv2.GaussianBlur(error, (5,5), 0)


# -------------------------------
# HYBRID DETECTION
# -------------------------------
def detect(img_path, out_dir):
    img = cv2.imread(img_path)
    h,w = img.shape[:2]

    rgb_err = get_rgb_error(img)
    gray_err = get_gray_error(img)

    # 🔥 HYBRID COMBINATION
    combined = 0.5 * rgb_err + 0.5 * gray_err

    # 🔥 GLOBAL FILTER
    if combined.max() < 0.16:
        boxes = []
    else:
        thresh = max(np.percentile(combined, 95), 0.16)
        mask = (combined > thresh).astype("uint8") * 255

        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for c in contours:
            x,y,bw,bh = cv2.boundingRect(c)

            if bw*bh < 200:
                continue

            x1 = int(x*w/256)
            y1 = int(y*h/256)
            x2 = int((x+bw)*w/256)
            y2 = int((y+bh)*h/256)

            boxes.append([x1,y1,x2,y2])

    # -------------------------------
    # DRAW
    # -------------------------------
    vis = img.copy()
    for b in boxes:
        cv2.rectangle(vis,(b[0],b[1]),(b[2],b[3]),(0,0,255),2)

    os.makedirs(out_dir, exist_ok=True)
    name = os.path.basename(img_path)

    cv2.imwrite(os.path.join(out_dir, name), vis)

    with open(os.path.join(out_dir, name+".json"), "w") as f:
        json.dump({"boxes": boxes}, f)


# -------------------------------
# RUN
# -------------------------------
def run(input_dir, output_dir):
    for f in os.listdir(input_dir):
        if f.endswith((".jpg", ".png", ".jpeg")):
            detect(os.path.join(input_dir, f), output_dir)


if __name__ == "__main__":
    run()