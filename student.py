"""
Module: student.py
Description: Rigorous Distillation and Verification Framework for Lightweight Student
             Neural Network (MLP Regression) fitting Scalar Dynamic Point Spread Function
             (PSF) Transmission Manifolds.

Academic & Technical Precision Notes:
1. Teacher Color Channel Homogenization:
   In the original teacher model (train.py lines 99-103), the network output net(feat) has 3 channels,
   but is immediately collapsed into a scalar via torch.mean(dynamic_mod_3ch, dim=-1, keepdim=True).
   The optical radiance strictly follows C_out = C_in * transmission. Hence, the teacher transmission
   is inherently a 1D scalar field. The projection in query_teacher_transmission() mathematically recovers
   this exact scalar without loss, while faithfully reflecting the teacher's built-in color-channel compression.
2. True 2D PSF Space Integration:
   Energy conservation is enforced via numerical discrete surface integration over a dedicated 2D spatial
   grid [-2.0, 2.0]^2, rather than batch-wise mean differences.
3. Decoupled Independent Regular Grid Evaluation:
   The authoritative validation is conducted exclusively on an independent deterministic 3D tensor grid
   (10,086 points) after loading the serialized student_psf_model.pth from disk.
4. Honest Attribution:
   Fitting the Ensemble Mean manifold aims at noise smoothing and variance reduction. It explicitly does
   NOT claim lossless equivalence to any arbitrary single teacher model.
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
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
ENSEMBLE_DIR = os.path.join(CHECKPOINT_DIR, "ensemble")
RENDER_EVAL_DIR = os.path.join(BASE_DIR, "renders", "psf_evaluation")
STUDENT_CKPT_PATH = os.path.join(CHECKPOINT_DIR, "student_psf_model.pth")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from train import CRTDynamicPSFNet

# 1. 学生网络架构: 紧凑 MLP 回归器 + Sigmoid 物理有界约束

class StudentPSFRegressor(nn.Module):
    def __init__(self, in_features=6, hidden_dim=16, num_layers=2, act="gelu"):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        layers = []
        layers.append(nn.Linear(in_features, hidden_dim))
        if act.lower() == "gelu":
            layers.append(nn.GELU())
        elif act.lower() == "relu":
            layers.append(nn.ReLU(inplace=True))
        else:
            layers.append(nn.Identity())
            
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            if act.lower() == "gelu":
                layers.append(nn.GELU())
            elif act.lower() == "relu":
                layers.append(nn.ReLU(inplace=True))
            else:
                layers.append(nn.Identity())
                
        # 纯线性回归输出层 + Sigmoid 保证标量透射率严格落在 (0, 1) 物理区间
        layers.append(nn.Linear(hidden_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def evaluate_psf(self, c_rgb, dx, dy):
        shape_c = c_rgb.shape[:-1]
        shape_d = dx.shape[:-1]
        common_shape = torch.broadcast_shapes(shape_c, shape_d)
        
        c_exp = c_rgb.expand(*common_shape, 3)
        dx_exp = dx.expand(*common_shape, 1)
        dy_exp = dy.expand(*common_shape, 1)
        r2_iso = dx_exp ** 2 + dy_exp ** 2
        
        feat = torch.cat([c_exp, dx_exp, dy_exp, r2_iso], dim=-1)
        trans = self.forward(feat)
        return c_exp * trans

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# 2. 教师加载与无偏标量透射率提取

def load_all_teacher_models(device=DEVICE):
    teachers = {}
    base_ckpt = os.path.join(CHECKPOINT_DIR, "best_psf_model.pth")
    if os.path.exists(base_ckpt):
        data = torch.load(base_ckpt, map_location=device)
        m = CRTDynamicPSFNet().to(device)
        m.load_state_dict(data["model_state_dict"])
        m.eval()
        teachers["Baseline"] = m
        
    if os.path.exists(ENSEMBLE_DIR):
        for fname in sorted(os.listdir(ENSEMBLE_DIR)):
            if fname.endswith(".pth"):
                k = fname.replace("best_psf_model_", "Batch_").replace(".pth", "")
                path = os.path.join(ENSEMBLE_DIR, fname)
                data = torch.load(path, map_location=device)
                m = CRTDynamicPSFNet().to(device)
                m.load_state_dict(data["model_state_dict"])
                m.eval()
                teachers[k] = m
                
    print(f"[Teachers] Loaded {len(teachers)} models: {list(teachers.keys())}")
    return teachers

def query_teacher_transmission(teacher_model, c_in, dx, dy):
    """
    通过最小二乘内积反解教师内部的真实标量 transmission.
    在 train.py 中，教师内部是: psf_out = c_in * transmission
    其中 transmission 是严格的标量 (train.py L100-103)。
    通过内积: <psf_out, c_in> / (||c_in||^2 + eps) = transmission
    在数学上严格等价于提取其内部标量。
    """
    with torch.no_grad():
        psf_out = teacher_model.evaluate_psf(c_in, dx, dy)
        dot_num = torch.sum(psf_out * c_in, dim=-1, keepdim=True)
        dot_den = torch.sum(c_in * c_in, dim=-1, keepdim=True)
        eps = 1e-7
        trans = dot_num / (dot_den + eps)
        return torch.clamp(trans, 0.0, 1.0)

# 3. 二维空间积分能量守恒与复合物理损失 (True 2D Surface Integral Loss)

class True2DSpaceFluxConservationLoss(nn.Module):
    """
    严谨的 2D PSF 空间表面积分辐射通量守恒损失:
    在固定的 2D 正方形网格 D = [-2.0, 2.0]^2 上执行数值二重黎曼和面积分:
        Phi(C) = ∬_D T(C, x, y) dx dy ≈ sum_{i,j} T(C, x_i, y_j) * Delta_x * Delta_y
    约束学生与教师在给定色彩激励下的全视场总辐射能量比值严格吻合。
    """
    def __init__(self, grid_res=21, device=DEVICE):
        super().__init__()
        self.grid_res = grid_res
        xs = np.linspace(-2.0, 2.0, grid_res, dtype=np.float32)
        ys = np.linspace(-2.0, 2.0, grid_res, dtype=np.float32)
        self.dx_val = float(xs[1] - xs[0])
        self.dy_val = float(ys[1] - ys[0])
        self.dA = self.dx_val * self.dy_val
        
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        self.grid_dx = torch.from_numpy(gx).flatten().unsqueeze(-1).to(device) # [N_pts, 1]
        self.grid_dy = torch.from_numpy(gy).flatten().unsqueeze(-1).to(device) # [N_pts, 1]
        self.grid_r2 = self.grid_dx ** 2 + self.grid_dy ** 2
        self.n_pts = len(self.grid_dx)

    def compute_2d_flux(self, model_eval_fn, c_stimulus):
        """
        计算单色或多色刺激下的 2D 空间辐射通量积分
        c_stimulus: [K, 3]
        """
        K = len(c_stimulus)
        c_exp = c_stimulus.unsqueeze(1).expand(K, self.n_pts, 3).reshape(K * self.n_pts, 3)
        dx_exp = self.grid_dx.unsqueeze(0).expand(K, self.n_pts, 1).reshape(K * self.n_pts, 1)
        dy_exp = self.grid_dy.unsqueeze(0).expand(K, self.n_pts, 1).reshape(K * self.n_pts, 1)
        r2_exp = self.grid_r2.unsqueeze(0).expand(K, self.n_pts, 1).reshape(K * self.n_pts, 1)
        
        feat = torch.cat([c_exp, dx_exp, dy_exp, r2_exp], dim=-1)
        t_vals = model_eval_fn(feat).view(K, self.n_pts) # [K, n_pts]
        # 离散求和近似 2D 空间积分
        flux = torch.sum(t_vals, dim=-1) * self.dA # [K]
        return flux

class RigorousPhysicsPSFLoss(nn.Module):
    """
    严谨物理多目标复合损失:
    1. L_MSE: 全局相空间重构均方误差
    2. L_L1 : 全局 L1 鲁棒误差
    3. L_Peak: 物理受激核心点 (dx=0, dy=0) 相对误差惩罚
    4. L_Flux: 真实 2D 空间离散积分辐射能量守恒损失
    """
    def __init__(self, lambda_l1=0.2, lambda_peak=0.5, lambda_flux=0.5, grid_res=21, device=DEVICE):
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_peak = lambda_peak
        self.lambda_flux = lambda_flux
        self.flux_checker = True2DSpaceFluxConservationLoss(grid_res=grid_res, device=device)
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, student_model, pred_t, target_t, bx, teachers, target_mode):
        loss_mse = self.mse(pred_t, target_t)
        loss_l1 = self.l1(pred_t, target_t)
        
        # 中心峰值损失 (dx=0, dy=0)
        c_sub = bx[:32, :3] # 取当前 batch 前 32 个激发样点
        z = torch.zeros((len(c_sub), 1), device=bx.device)
        feat_center = torch.cat([c_sub, z, z, z], dim=-1)
        pred_center = student_model(feat_center)
        with torch.no_grad():
            if target_mode == "ensemble_mean":
                tgt_center = torch.stack([query_teacher_transmission(t, c_sub, z, z) for t in teachers.values()], dim=0).mean(dim=0)
            else:
                tgt_center = query_teacher_transmission(teachers[target_mode], c_sub, z, z)
        loss_peak = self.l1(pred_center, tgt_center)
        
        # 真实 2D 空间面积分通量守恒损失
        c_stim = bx[:8, :3] # 选 8 个刺激样点进行空间积分检验
        flux_student = self.flux_checker.compute_2d_flux(student_model, c_stim)
        with torch.no_grad():
            if target_mode == "ensemble_mean":
                flux_t_list = []
                for t_net in teachers.values():
                    # 封装教师评估函数
                    def t_fn(f, t_curr=t_net):
                        return query_teacher_transmission(t_curr, f[:, :3], f[:, 3:4], f[:, 4:5])
                    flux_t_list.append(self.flux_checker.compute_2d_flux(t_fn, c_stim))
                flux_target = torch.stack(flux_t_list, dim=0).mean(dim=0)
            else:
                t_net = teachers[target_mode]
                def t_fn(f):
                    return query_teacher_transmission(t_net, f[:, :3], f[:, 3:4], f[:, 4:5])
                flux_target = self.flux_checker.compute_2d_flux(t_fn, c_stim)
                
        loss_flux = torch.mean(torch.abs(flux_student - flux_target) / (flux_target + 1e-5))
        
        total_loss = loss_mse + self.lambda_l1 * loss_l1 + self.lambda_peak * loss_peak + self.lambda_flux * loss_flux
        return total_loss, loss_mse, loss_l1, loss_peak, loss_flux

# 4. 训练流程 (纯训练，验证与最终报告完全解耦)

def extract_training_dataset(teachers, target_mode="ensemble_mean", n_samples=32000, seed=42, device=DEVICE):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    n_half = n_samples // 2
    lumas = torch.rand(n_half, 1, device=device)
    c_gray = lumas.repeat(1, 3)
    c_rand = torch.rand(n_samples - n_half, 3, device=device)
    c_in = torch.cat([c_gray, c_rand], dim=0)
    
    n_core = int(n_samples * 0.65)
    n_wide = n_samples - n_core
    dx = torch.cat([(torch.rand(n_core, 1, device=device) - 0.5) * 2.0, (torch.rand(n_wide, 1, device=device) - 0.5) * 4.0], dim=0)
    dy = torch.cat([(torch.rand(n_core, 1, device=device) - 0.5) * 2.0, (torch.rand(n_wide, 1, device=device) - 0.5) * 4.0], dim=0)
    r2 = dx ** 2 + dy ** 2
    
    features = torch.cat([c_in, dx, dy, r2], dim=-1)
    
    if target_mode == "ensemble_mean":
        t_list = [query_teacher_transmission(t_net, c_in, dx, dy) for t_net in teachers.values()]
        target_t = torch.stack(t_list, dim=0).mean(dim=0)
    else:
        target_t = query_teacher_transmission(teachers[target_mode], c_in, dx, dy)
        
    return features, target_t

def run_training_pipeline(student_model, teachers, target_mode="ensemble_mean",
                          epochs=35, batch_size=256, lr=1e-3, seed=42):
    torch.manual_seed(seed)
    features, targets = extract_training_dataset(teachers, target_mode=target_mode, n_samples=32000, seed=seed)
    
    # 纯训练集迭代
    train_ds = TensorDataset(features, targets)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    optimizer = torch.optim.AdamW(student_model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = RigorousPhysicsPSFLoss(lambda_l1=0.2, lambda_peak=0.5, lambda_flux=0.5, device=DEVICE)
    
    print("=" * 95)
    print(f"[Training] Starting Student PSF Regressor Training:")
    print(f"  Architecture : 6 -> {student_model.hidden_dim} -> ... -> 1 (Layers: {student_model.num_layers}) + Sigmoid")
    print(f"  Target Mode  : {target_mode} (Ensemble Mean manifold smoothing)")
    print(f"  Samples      : {len(features)} points, BatchSize={batch_size}, Epochs={epochs}")
    print("=" * 95)
    
    t0 = time.time()
    for ep in range(1, epochs + 1):
        student_model.train()
        running_tot, running_mse, running_flux = 0.0, 0.0, 0.0
        
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = student_model(bx)
            tot_loss, l_mse, _, _, l_flux = criterion(student_model, pred, by, bx, teachers, target_mode)
            tot_loss.backward()
            optimizer.step()
            
            running_tot += tot_loss.item() * len(bx)
            running_mse += l_mse.item() * len(bx)
            running_flux += l_flux.item() * len(bx)
            
        scheduler.step()
        if ep % 5 == 0 or ep == epochs:
            ep_tot = running_tot / len(features)
            ep_mse = running_mse / len(features)
            ep_rmse = math.sqrt(ep_mse)
            ep_flux = running_flux / len(features)
            print(f"Epoch [{ep:02d}/{epochs:02d}] | Loss: {ep_tot:.5f} | Train RMSE: {ep_rmse:.5f} | 2D Flux RelErr: {ep_flux*100.0:.2f}%")
            
    dt = time.time() - t0
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    state = {
        "epoch": epochs,
        "model_state_dict": {k: v.cpu() for k, v in student_model.state_dict().items()},
        "target_mode": target_mode,
        "params": student_model.count_parameters(),
        "seed": seed,
        "train_time_sec": dt
    }
    torch.save(state, STUDENT_CKPT_PATH)
    print(f"\n[Checkpoint] Saved trained student checkpoint to: {STUDENT_CKPT_PATH} (Duration: {dt:.1f}s)")
    return STUDENT_CKPT_PATH

# 5. 独立规则网格测试套件 (Independent Regular Grid Authoritative Benchmark)

def run_independent_regular_grid_benchmark(ckpt_path, teachers, device=DEVICE):
    """
    权威独立评测函数:
    必须从磁盘完整反序列化加载 student_psf_model.pth，
    在完全独立的确定性 3D 规则张量网格 (10,086 点) 上执行无偏评估。
    """
    print("\n" + "=" * 120)
    print("AUTHORITATIVE INDEPENDENT REGULAR GRID EVALUATION")
    print(f"Source Checkpoint : {ckpt_path}")
    print(f"Sampling Grid     : 6 Perception Luminance Levels × 41×41 Space Grid = 10,086 Deterministic Points")
    print("=" * 120)
    
    # 1. 严格从磁盘加载模型
    ckpt = torch.load(ckpt_path, map_location=device)
    student = StudentPSFRegressor(in_features=6, hidden_dim=16, num_layers=2, act="gelu").to(device)
    student.load_state_dict(ckpt["model_state_dict"])
    student.eval()
    
    # 2. 构造确定性测试网格
    luma_steps = [0.05, 0.15, 0.30, 0.50, 0.75, 1.00]
    n_space = 41
    xs = np.linspace(-2.0, 2.0, n_space, dtype=np.float32)
    ys = np.linspace(-2.0, 2.0, n_space, dtype=np.float32)
    dx_val = float(xs[1] - xs[0])
    dy_val = float(ys[1] - ys[0])
    dA = dx_val * dy_val
    
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    grid_dx = torch.from_numpy(gx).flatten().unsqueeze(-1).to(device)
    grid_dy = torch.from_numpy(gy).flatten().unsqueeze(-1).to(device)
    grid_r2 = grid_dx ** 2 + grid_dy ** 2
    
    benchmarks = dict(teachers)
    
    print(f"{'Benchmark Target':<18} | {'RMSE':<9} | {'MAE':<9} | {'Max Err':<9} | {'P95 Err':<9} | {'Peak RelErr':<13} | {'2D Flux RelErr':<15}")
    print("-" * 120)
    
    results = {}
    with torch.no_grad():
        for b_name in list(benchmarks.keys()) + ["Ensemble_Mean"]:
            all_diffs = []
            all_abs_diffs = []
            peak_errors = []
            flux_errors = []
            
            for luma_val in luma_steps:
                c_in = torch.tensor([[luma_val, luma_val, luma_val]], device=device).expand(len(grid_dx), 3)
                feat = torch.cat([c_in, grid_dx, grid_dy, grid_r2], dim=-1)
                
                # 学生网络预测
                pred_t = student(feat).squeeze(-1) # [1681]
                
                # 目标教师响应 (Teacher Target Reference)
                if b_name == "Ensemble_Mean":
                    gt_t = torch.stack([query_teacher_transmission(t, c_in, grid_dx, grid_dy).squeeze(-1) for t in teachers.values()], dim=0).mean(dim=0)
                else:
                    gt_t = query_teacher_transmission(benchmarks[b_name], c_in, grid_dx, grid_dy).squeeze(-1)
                    
                diff = pred_t - gt_t
                abs_diff = torch.abs(diff)
                all_diffs.append(diff)
                all_abs_diffs.append(abs_diff)
                
                # 中心峰值误差
                center_idx = (n_space // 2) * n_space + (n_space // 2)
                p_gt = gt_t[center_idx].item()
                p_pred = pred_t[center_idx].item()
                peak_errors.append(abs(p_pred - p_gt) / max(p_gt, 1e-6))
                
                #2D 空间积分通量误差
                flux_gt = (torch.sum(gt_t) * dA).item()
                flux_pred = (torch.sum(pred_t) * dA).item()
                flux_errors.append(abs(flux_pred - flux_gt) / max(flux_gt, 1e-6))
                
            all_diffs_cat = torch.cat(all_diffs)
            all_abs_diffs_cat = torch.cat(all_abs_diffs)
            
            rmse = torch.sqrt(torch.mean(all_diffs_cat ** 2)).item()
            mae = torch.mean(all_abs_diffs_cat).item()
            max_err = torch.max(all_abs_diffs_cat).item()
            p95_err = torch.quantile(all_abs_diffs_cat, 0.95).item()
            mean_peak_err = float(np.mean(peak_errors)) * 100.0
            mean_flux_err = float(np.mean(flux_errors)) * 100.0
            
            results[b_name] = {
                "rmse": rmse, "mae": mae, "max_err": max_err, "p95_err": p95_err,
                "peak_err_pct": mean_peak_err, "flux_err_pct": mean_flux_err
            }
            print(f"{b_name:<18} | {rmse:<9.5f} | {mae:<9.5f} | {max_err:<9.5f} | {p95_err:<9.5f} | {mean_peak_err:<11.2f}% | {mean_flux_err:<13.2f}%")
            
    print("=" * 120)
    return results, student

def generate_visual_psf_maps(student, teachers, output_dir=RENDER_EVAL_DIR, device=DEVICE):
    os.makedirs(output_dir, exist_ok=True)
    N = 64
    xs = np.linspace(-2.0, 2.0, N, dtype=np.float32)
    ys = np.linspace(-2.0, 2.0, N, dtype=np.float32)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    
    grid_dx = torch.from_numpy(gx).flatten().unsqueeze(-1).to(device)
    grid_dy = torch.from_numpy(gy).flatten().unsqueeze(-1).to(device)
    grid_r2 = grid_dx ** 2 + grid_dy ** 2
    c_white = torch.tensor([[1.0, 1.0, 1.0]], device=device).expand(len(grid_dx), 3)
    feat = torch.cat([c_white, grid_dx, grid_dy, grid_r2], dim=-1)
    
    with torch.no_grad():
        t_ens = torch.stack([query_teacher_transmission(t, c_white, grid_dx, grid_dy).squeeze(-1) for t in teachers.values()], dim=0).mean(dim=0)
        img_teacher = t_ens.view(N, N).cpu().numpy()
        
        t_stud = student(feat).squeeze(-1)
        img_student = t_stud.view(N, N).cpu().numpy()
        img_diff = np.abs(img_student - img_teacher)
        
    def to_u8(arr, vmin=0.0, vmax=0.5):
        norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-5), 0.0, 1.0)
        return (norm * 255.0).astype(np.uint8)
        
    canvas = np.concatenate([to_u8(img_teacher), to_u8(img_student), to_u8(img_diff, vmin=0.0, vmax=0.05)], axis=1)
    canvas_large = Image.fromarray(canvas).resize((192 * 4, 64 * 4), Image.Resampling.NEAREST)
    out_path = os.path.join(output_dir, "student_vs_teacher_2d_psf.png")
    canvas_large.save(out_path)
    print(f"[Visual] 2D PSF Comparison saved to: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rigorous Student PSF Training and Independent Benchmark")
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs (default: 35)")
    parser.add_argument("--target", type=str, default="ensemble_mean", help="Fitting target")
    parser.add_argument("--seed", type=int, default=42, help="Seed (default: 42)")
    args = parser.parse_args()
    
    # 1. 加载教师模型
    teachers = load_all_teacher_models(device=DEVICE)
    if not teachers:
        print("[Error] No teachers found.")
        sys.exit(1)
        
    # 2. 初始化学生网络
    student = StudentPSFRegressor(in_features=6, hidden_dim=16, num_layers=2, act="gelu").to(DEVICE)
    
    # 3. 运行实际训练并落盘保存 checkpoints/student_psf_model.pth
    ckpt_path = run_training_pipeline(student, teachers, target_mode=args.target, epochs=args.epochs, seed=args.seed)
    
    # 4. 独立从磁盘加载检查点，在 10,086 点规则张量网格上运行权威测试
    results, reloaded_student = run_independent_regular_grid_benchmark(ckpt_path, teachers, device=DEVICE)
    
    # 5. 生成 2D PSF 渲染对比图
    generate_visual_psf_maps(reloaded_student, teachers, device=DEVICE)
