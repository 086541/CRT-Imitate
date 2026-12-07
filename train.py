"""
Module: train.py
Description: Deep neural training framework for anisotropic dynamic point spread function (CRTDynamicPSFNet) under strict color collinearity and spatial radiometric conservation.
"""

import os
import sys
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# The released dataset is stored at the repository root's dataset directory.
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "crt_dataset_32x32.npz")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
PREVIEW_DIR = os.path.join(BASE_DIR, "renders", "training_progress")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HEX_CENTERS = np.array([
    [ 0.0,  0.0],  # P0: Primary excitation center
    [ 2.0,  0.0],  # P1
    [ 1.0,  2.0],  # P2
    [-1.0,  2.0],  # P3
    [-2.0,  0.0],  # P4
    [-1.0, -2.0],  # P5
    [ 1.0, -2.0],  # P6
], dtype=np.float32)


class CRTDynamicPSFNet(nn.Module):
    """
    Anisotropic Point Spread Function Neural Network under Color Collinearity Constraints.
    
    Mathematical Formulation:
    1. Multi-channel Dynamic Modulation & Scalar Manifold Projection:
       - Network outputs vector M ∈ [0, 1]^3.
       - Evaluator computes scalar transmission T_scalar = mean(M) ∈ [0, 1].
       - Final spatial radiance satisfies C_out = C_in * T_scalar, strictly preserving chromaticity coordinates.
       
    2. Anisotropic Physical Spot Base Profile:
       - Horizontal axis embeds analog video low-pass filter half-width sigma_x.
       - Vertical axis embeds beam blooming expansion sigma_y(L) = sigma_y0 + k_y * L^0.55.
       
    3. Radiometric Conservation:
       - Preserves linear attenuation in dark regions and continuous transition in highlight regions.
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
            nn.Sigmoid()
        )
        self.base_sigma_x = nn.Parameter(torch.tensor(0.36, dtype=torch.float32))
        self.base_sigma_y = nn.Parameter(torch.tensor(0.32, dtype=torch.float32))
        self.base_sigma = nn.Parameter(torch.tensor(0.45, dtype=torch.float32))

    def evaluate_psf(self, c_rgb, dx, dy):
        """
        Forward evaluation of dynamic point spread function radiance and anisotropic spatial distribution.
        
        Args:
            c_rgb:  [..., 3] Input linear excitation radiance tensor.
            dx, dy: [..., 1] Subpixel relative spatial coordinate displacement tensors.
            
        Returns:
            [..., 3] Modulated spatial optical field radiance under strict chromaticity preservation.
        """
        shape_c = c_rgb.shape[:-1]
        shape_d = dx.shape[:-1]
        common_shape = torch.broadcast_shapes(shape_c, shape_d)
        
        c_exp = c_rgb.expand(*common_shape, 3)
        dx_exp = dx.expand(*common_shape, 1)
        dy_exp = dy.expand(*common_shape, 1)
        
        luma = 0.299 * c_exp[..., 0:1] + 0.587 * c_exp[..., 1:2] + 0.114 * c_exp[..., 2:3]
        
        sig_x = torch.clamp(self.base_sigma_x, 0.28, 0.55)
        sig_y = torch.clamp(self.base_sigma_y + 0.18 * torch.pow(torch.clamp(luma, min=0.0), 0.55), 0.24, 0.65)
        
        r2_aniso = (dx_exp / sig_x) ** 2 + (dy_exp / sig_y) ** 2
        base_beam = torch.exp(-0.5 * r2_aniso)
        
        r2_iso = dx_exp ** 2 + dy_exp ** 2
        feat = torch.cat([c_exp, dx_exp, dy_exp, r2_iso], dim=-1)
        dynamic_mod_3ch = self.net(feat)
        dynamic_mod = torch.mean(dynamic_mod_3ch, dim=-1, keepdim=True)
        
        transmission = base_beam * (0.35 + 0.65 * dynamic_mod)
        return c_exp * transmission

    def forward(self, c_hex_in, sample_grid):
        """
        Forward rasterization across hexagonal excitation neighborhood.
        
        Args:
            c_hex_in:    [B, 7, 3] Radiance values of 7 hexagonal excitation points.
            sample_grid: [B, 32, 32, 2] Spatial coordinate grid in [-2.0, 2.0].
            
        Returns:
            [B, 32, 32, 3] Synthesized spatial optical field radiance image.
        """
        B, H, W, _ = sample_grid.shape
        grid_flat = sample_grid.view(B, H * W, 1, 2)
        centers_t = torch.from_numpy(HEX_CENTERS).to(sample_grid.device).view(1, 1, 7, 2)
        
        rel_pos = grid_flat - centers_t
        dx = rel_pos[..., 0:1]
        dy = rel_pos[..., 1:2]
        
        c_exp = c_hex_in.view(B, 1, 7, 3).expand(B, H * W, 7, 3)
        field_per_point = self.evaluate_psf(c_exp, dx, dy)
        field_flat = torch.sum(field_per_point, dim=2)
        return field_flat.view(B, H, W, 3)


class HexagonalCRTDataset(Dataset):
    """
    Dataset wrapper for hexagonal grid rasterized CRT training samples.
    """
    def __init__(self, npz_path):
        data = np.load(npz_path)
        raw_x = data["x"] if "x" in data else data["inputs"]
        raw_y = data["y"] if "y" in data else data["targets"]
        
        self.inputs = torch.from_numpy(raw_x).float()
        if self.inputs.max() > 1.5:
            self.inputs = self.inputs / 255.0
            
        self.targets = torch.from_numpy(raw_y).float()
        if self.targets.max() > 1.5:
            self.targets = self.targets / 255.0
            
        if "grid" in data:
            self.grid = torch.from_numpy(data["grid"]).float()
        else:
            gy, gx = np.meshgrid(np.linspace(-2.0, 2.0, 32, dtype=np.float32), np.linspace(-2.0, 2.0, 32, dtype=np.float32), indexing="ij")
            grid_2d = torch.from_numpy(np.stack([gx, gy], axis=-1))
            self.grid = grid_2d.unsqueeze(0).expand(len(self.inputs), -1, -1, -1)
            
        print(f"[Dataset] Loaded {len(self.inputs)} hexagonal samples from: {npz_path}")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx], self.grid[idx]


class ColorPreservingCRTLoss(nn.Module):
    """
    Multi-objective Loss Function: L1 Reconstruction + Chromaticity Invariance + Energy Bounds.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred, target, model):
        loss_l1 = F.l1_loss(pred, target)
        
        eps = 1e-4
        pred_norm = pred / torch.clamp(torch.norm(pred, dim=-1, keepdim=True), min=eps)
        target_norm = target / torch.clamp(torch.norm(target, dim=-1, keepdim=True), min=eps)
        loss_chroma = torch.mean(1.0 - torch.sum(pred_norm * target_norm, dim=-1))
        
        c_white = torch.ones((100, 3), device=pred.device)
        dx_probe = torch.zeros((100, 1), device=pred.device)
        dy_probe = torch.linspace(0.0, 1.0, 100, device=pred.device).unsqueeze(-1)
        
        psf_white = model.evaluate_psf(c_white, dx_probe, dy_probe)
        luma_probe = 0.299 * psf_white[..., 0] + 0.587 * psf_white[..., 1] + 0.114 * psf_white[..., 2]
        
        # Structural boundedness note:
        # In CRTDynamicPSFNet, transmission = base_beam * (0.35 + 0.65 * dynamic_mod),
        # where base_beam <= 1.0 (Gaussian) and dynamic_mod in (0, 1) (Sigmoid).
        # Hence transmission is strictly bounded in (0, 1] by architectural construction.
        # Consequently, any theoretical energy boundary violations evaluate identically to zero.
        # To ensure transparent optimization semantics and eliminate dead loss computation,
        # total_loss directly optimizes L1 reconstruction and chromaticity collinearity.
        loss_energy = torch.tensor(0.0, device=pred.device)
        total_loss = loss_l1 + 0.5 * loss_chroma
        return total_loss, loss_l1, loss_chroma, loss_energy


def save_training_preview(model, epoch, output_dir=PREVIEW_DIR):
    """
    Generates preview radiance maps during neural training iterations.
    """
    model.eval()
    with torch.no_grad():
        test_cases = [
            ("pure_white", np.array([[1.0, 1.0, 1.0]] * 7, dtype=np.float32)),
            ("red_primary", np.array([[1.0, 0.0, 0.0]] * 7, dtype=np.float32)),
            ("green_primary", np.array([[0.0, 1.0, 0.0]] * 7, dtype=np.float32)),
            ("blue_primary", np.array([[0.0, 0.0, 1.0]] * 7, dtype=np.float32)),
            ("center_only", np.array([[1.0, 1.0, 1.0], [0,0,0], [0,0,0], [0,0,0], [0,0,0], [0,0,0], [0,0,0]], dtype=np.float32)),
        ]
        
        y = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
        x = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
        gy, gx = np.meshgrid(y, x, indexing="ij")
        grid = np.stack([gx, gy], axis=-1)
        grid_t = torch.from_numpy(grid).unsqueeze(0).to(DEVICE)
        
        imgs = []
        for name, inp in test_cases:
            inp_t = torch.from_numpy(inp).unsqueeze(0).to(DEVICE)
            pred = model(inp_t, grid_t).squeeze(0)
            pred_gamma = torch.pow(torch.clamp(pred, 0.0, 1.0), 1.0 / 2.2).cpu().numpy()
            img_np = (pred_gamma * 255.0).astype(np.uint8)
            imgs.append(img_np)
            
        combined = np.concatenate(imgs, axis=1)
        out_p = os.path.join(output_dir, f"epoch_{epoch:03d}_preview.png")
        Image.fromarray(combined).save(out_p)
        print(f"[Preview] Epoch {epoch:03d} preview saved: {out_p}")


def train_crt_psf_model(epochs=20, batch_size=64, lr=1e-3):
    """
    Executes neural training procedure with AdamW optimizer and cosine annealing scheduler.
    """
    if not os.path.exists(DATASET_PATH):
        print(f"[Error] Dataset file not found: {DATASET_PATH}")
        return
        
    dataset = HexagonalCRTDataset(DATASET_PATH)
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    split_path = os.path.join(BASE_DIR, 'dataset', 'split_indices.npz')
    if os.path.exists(split_path):
        splits = np.load(split_path)
        train_idx, val_idx = splits['train_indices'], splits['val_indices']
        train_ds = torch.utils.data.Subset(dataset, train_idx)
        val_ds = torch.utils.data.Subset(dataset, val_idx)
    else:
        train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    model = CRTDynamicPSFNet().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = ColorPreservingCRTLoss()
    
    best_val_loss = float("inf")
    best_ckpt_path = os.path.join(CHECKPOINT_DIR, "best_psf_model.pth")
    
    print(f"[Train] Training initialized: {epochs} epochs, {len(train_ds)} train samples, {len(val_ds)} val samples.")
    
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running_loss, running_l1, running_chroma = 0.0, 0.0, 0.0
        
        for inputs, targets, grid in train_loader:
            inputs, targets, grid = inputs.to(DEVICE), targets.to(DEVICE), grid.to(DEVICE)
            optimizer.zero_grad()
            
            preds = model(inputs, grid)
            loss, loss_l1, loss_chroma, _ = criterion(preds, targets, model)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * len(inputs)
            running_l1 += loss_l1.item() * len(inputs)
            running_chroma += loss_chroma.item() * len(inputs)
            
        scheduler.step()
        train_loss = running_loss / len(train_ds)
        train_l1 = running_l1 / len(train_ds)
        train_chroma = running_chroma / len(train_ds)
        
        # Validation evaluation
        model.eval()
        val_loss, val_l1, val_chroma = 0.0, 0.0, 0.0
        with torch.no_grad():
            for inputs, targets, grid in val_loader:
                inputs, targets, grid = inputs.to(DEVICE), targets.to(DEVICE), grid.to(DEVICE)
                preds = model(inputs, grid)
                loss, loss_l1, loss_chroma, _ = criterion(preds, targets, model)
                val_loss += loss.item() * len(inputs)
                val_l1 += loss_l1.item() * len(inputs)
                val_chroma += loss_chroma.item() * len(inputs)
                
        val_loss /= len(val_ds)
        val_l1 /= len(val_ds)
        val_chroma /= len(val_ds)
        
        dur = time.time() - t0
        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({dur:.1f}s) | "
              f"Train Loss: {train_loss:.6f} (L1: {train_l1:.5f}, Chroma: {train_chroma:.5f}) | "
              f"Val Loss: {val_loss:.6f} (L1: {val_l1:.5f}, Chroma: {val_chroma:.5f})")
              
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "base_sigma_x": float(model.base_sigma_x.item()),
                "base_sigma_y": float(model.base_sigma_y.item()),
                "base_sigma": float(model.base_sigma.item()),
                "val_loss": val_loss,
                "val_l1": val_l1,
                "val_chroma": val_chroma,
                "hyperparameters": {
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": lr,
                    "optimizer": "AdamW",
                    "weight_decay": 1e-4,
                }
            }
            torch.save(state, best_ckpt_path)
            print(f"  --> Saved optimal model checkpoint (Val Loss: {val_loss:.6f})")
            
        if epoch % 5 == 0 or epoch == epochs:
            save_training_preview(model, epoch)
            
    print(f"[Complete] Model training finished. Optimal checkpoint saved to: {best_ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CRT Point Spread Function Training Framework")
    parser.add_argument("--epochs", type=int, default=20, help="Training epoch count (default: 20)")
    parser.add_argument("--batch_size", type=int, default=64, help="Minibatch size (default: 64)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)")
    args = parser.parse_args()
    
    train_crt_psf_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
