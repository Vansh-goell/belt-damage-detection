import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

# =========================
# DATASET (GRAYSCALE)
# =========================
class BeltDataset(Dataset):
    def __init__(self, folder):
        self.paths = [os.path.join(folder, f) for f in os.listdir(folder)]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx], cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (256, 256))
        img = img.astype(np.float32) / 255.0

        img = torch.tensor(img).unsqueeze(0)  # [1, H, W]
        return img


# =========================
# SSIM LOSS (1 CHANNEL)
# =========================
class SSIMLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        mu_x = F.avg_pool2d(x, 3, 1, 1)
        mu_y = F.avg_pool2d(y, 3, 1, 1)

        sigma_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x ** 2
        sigma_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y ** 2
        sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y

        ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))

        return 1 - ssim.mean(dim=[1,2,3])


# =========================
# MEMORY MODULE
# =========================
class MemoryModule(nn.Module):
    def __init__(self, num_slots=100, dim=64*8*8):
        super().__init__()
        self.memory = nn.Parameter(torch.randn(num_slots, dim))

    def forward(self, z):
        B = z.shape[0]
        z_flat = z.view(B, -1)

        mem = F.normalize(self.memory, dim=1)
        z_norm = F.normalize(z_flat, dim=1)

        attn = torch.matmul(z_norm, mem.T)
        attn = F.softmax(attn, dim=1)

        z_hat = torch.matmul(attn, self.memory)
        z_hat = z_hat.view_as(z)

        return z_hat


# =========================
# AUTOENCODER (1 CHANNEL)
# =========================
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1,16,3,2,1), nn.ReLU(),
            nn.Conv2d(16,32,3,2,1), nn.ReLU(),
            nn.Conv2d(32,64,3,2,1), nn.ReLU(),
            nn.Conv2d(64,64,3,2,1), nn.ReLU(),
            nn.Conv2d(64,64,3,2,1), nn.ReLU(),
        )

        self.memory = MemoryModule()

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64,64,3,1,1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64,32,3,1,1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(32,16,3,1,1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(16,16,3,1,1), nn.ReLU(),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(16,1,3,1,1), nn.Sigmoid()
        )

    def forward(self, x):
        if self.training:
            x = x + torch.randn_like(x)*0.1

        z = self.encoder(x)
        z = self.memory(z)
        out = self.decoder(z)
        return out


# =========================
# TRAIN
# =========================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = BeltDataset("dataset/belt_crops/train")
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    model = Autoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    ssim = SSIMLoss()

    best = 1e9

    for epoch in range(35):
        total = 0

        for imgs in loader:
            imgs = imgs.to(device)

            recon = model(imgs)

            mse = ((imgs-recon)**2).mean(dim=[1,2,3])
            ssim_loss = ssim(recon, imgs)

            loss = (0.6*mse + 0.4*ssim_loss).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item()

        print(f"Epoch {epoch+1} Loss {total:.4f}")

        if total < best:
            best = total
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/autoencoder_gray.pth")

    print("✅ Gray model trained")


if __name__ == "__main__":
    train()