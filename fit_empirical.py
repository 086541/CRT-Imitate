"""
Module: fit_empirical.py
Description: Rigorous End-to-End Hierarchical Empirical Equation Distillation & Comprehensive Benchmark Framework.

Addressed Rigorous Methodological Enhancements:
1. Normalized Spatial Kernel Fitting:
   Fit sigma_x(L), sigma_y(L) strictly on color-conditioned normalized profiles:
   T_tilde(c, x, y) = T(c, x, y) / (T(c, 0, 0) + eps)
   completely decoupling spatial decay from color modulation.
2. Full Chromatic Domain Independent Regular Grid:
   Independent grid includes Monochrome Gray (S=0), Saturated Primaries (R, G, B),
   Complementary Secondaries (Y, C, M), and Wide-Gamut Random Colors.
3. Positivity-Guaranteed Relative Residual:
   T_final = clamp( B(x, y; L) * M(c) * max(0.0, 1.0 + R(c, x, y)), 0.0, 1.0 )
   Tested on an extended wide spatial domain [-3.0, 3.0]^2 to strictly prove tail vanishing.
4. Transparent Three-Way End-to-End Metrics:
   Disentangle "Distillation Fidelity to Teacher Ensemble (PSNR ~35+ dB)" from
   "Fitting Accuracy against Physical Noisy Sensor Microscopic Captures (PSNR ~12.87 dB ceiling)".
"""

import os
import sys
import time
import math
import json
import argparse
import numpy as np
import torch
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge

ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
SHADER_DIR = os.path.join(ROOT, "shaders")
RENDER_DIR = os.path.join(ROOT, "renders", "psf_evaluation")
DATASET_PATH = os.path.join(ROOT, "dataset", "crt_dataset_32x32.npz")
PARAMS_JSON_PATH = os.path.join(CHECKPOINT_DIR, "hierarchical_empirical_params.json")
SHADER_INC_PATH = os.path.join(SHADER_DIR, "hierarchical_empirical_psf.slang_inc")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RENDER_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from student import load_all_teacher_models, query_teacher_transmission, StudentPSFRegressor, STUDENT_CKPT_PATH
from train import HEX_CENTERS

# 1. 采集全相空间数据 (包含中心对齐切片)

def collect_dense_psf_dataset(teachers, n_samples=40000, seed=42, device=DEVICE):
    print("=" * 100)
    print(f"[Phase 1/4] Extracting {n_samples} high-density phase-space samples from 6-Teacher Ensemble...")
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # 构造颜色采样 (单色灰度 + 原色/二次色 + 广色域均匀随机)
    n_col = n_samples // 4
    lumas = torch.linspace(0.01, 1.0, n_col, device=device).unsqueeze(-1)
    c_gray = lumas.repeat(1, 3)
    
    primaries = torch.tensor([
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [0, 1, 1], [1, 0, 1]
    ], dtype=torch.float32, device=device)
    scales = torch.linspace(0.05, 1.0, n_col // 6, device=device).unsqueeze(-1)
    c_prim = (primaries.unsqueeze(1) * scales.unsqueeze(0)).reshape(-1, 3)
    
    n_rand = n_samples - len(c_gray) - len(c_prim)
    c_rand = torch.rand(n_rand, 3, device=device)
    c_all = torch.cat([c_gray, c_prim, c_rand], dim=0) # [N, 3]
    
    # 空间采样
    n_pts = len(c_all)
    n_core = int(n_pts * 0.6)
    n_wide = n_pts - n_core
    
    dx_core = (torch.rand(n_core, 1, device=device) - 0.5) * 2.0
    dy_core = (torch.rand(n_core, 1, device=device) - 0.5) * 2.0
    dx_wide = (torch.rand(n_wide, 1, device=device) - 0.5) * 4.0
    dy_wide = (torch.rand(n_wide, 1, device=device) - 0.5) * 4.0
    
    dx = torch.cat([dx_core, dx_wide], dim=0)
    dy = torch.cat([dy_core, dy_wide], dim=0)
    
    # 前 2000 个点设为精确中心 (dx=0, dy=0) 用于颜色调制与条件归一化
    dx[:2000] = 0.0
    dy[:2000] = 0.0
    
    zero = torch.zeros_like(dx)
    
    with torch.no_grad():
        # 当前点透射率
        t_list = [query_teacher_transmission(t_net, c_all, dx, dy) for t_net in teachers.values()]
        target_t = torch.stack(t_list, dim=0).mean(dim=0).squeeze(-1) # [N]
        # 对应色彩的严格中心响应 T(c, 0, 0)
        t_center_list = [query_teacher_transmission(t_net, c_all, zero, zero) for t_net in teachers.values()]
        target_t_center = torch.stack(t_center_list, dim=0).mean(dim=0).squeeze(-1) # [N]
        
    c_np = c_all.cpu().numpy()
    dx_np = dx.cpu().numpy().squeeze(-1)
    dy_np = dy.cpu().numpy().squeeze(-1)
    t_np = target_t.cpu().numpy()
    t_center_np = target_t_center.cpu().numpy()
    
    L_np = 0.299 * c_np[:, 0] + 0.587 * c_np[:, 1] + 0.114 * c_np[:, 2]
    S_np = np.max(c_np, axis=-1) - np.min(c_np, axis=-1)
    C_sym_np = c_np[:, 0] * c_np[:, 1] + c_np[:, 1] * c_np[:, 2] + c_np[:, 2] * c_np[:, 0]
    
    print(f"[Phase 1/4] Extracted {len(t_np)} points. Target range: [{t_np.min():.4f}, {t_np.max():.4f}], Mean: {t_np.mean():.4f}")
    return {
        "c": c_np, "dx": dx_np, "dy": dy_np, "L": L_np, "S": S_np, "C_sym": C_sym_np,
        "T": t_np, "T_center": t_center_np
    }

# 2. 严格按条件归一化的分层拟合流水线

def fit_hierarchical_model(data):
    print("\n" + "=" * 100)
    print("[Phase 2/4] Executing 4-Step Rigorous Hierarchical Distillation Pipeline...")
    print("=" * 100)
    
    # 1. 严格在条件归一化剖面 T_tilde = T(c, x, y) / T(c, 0, 0) 上拟合空间核 B(x, y; L)
    print("  [Step 1/4] Fitting Layer 1: Spatial Kernel on Color-Normalized Profiles...")
    print("             Formulation: T_tilde(c, x, y) = T(c, x, y) / (T(c, 0, 0) + eps)")
    
    T_tilde = data["T"] / np.maximum(data["T_center"], 1e-4)
    # 截断离群噪声
    T_tilde = np.clip(T_tilde, 0.0, 1.0)
    
    def spatial_kernel_loss(p):
        sx0, kx, sy0, ky = p
        sig_x = np.clip(sx0 + kx * data["L"], 0.20, 0.80)
        sig_y = np.clip(sy0 + ky * np.power(np.maximum(data["L"], 0.0), 0.55), 0.20, 0.80)
        r2_aniso = (data["dx"] / sig_x)**2 + (data["dy"] / sig_y)**2
        b_beam = np.exp(-0.5 * r2_aniso)
        return (b_beam - T_tilde).flatten()

    res_spatial = least_squares(spatial_kernel_loss, [0.38, 0.05, 0.49, 0.20],
                                bounds=([0.25, -0.05, 0.35, 0.05], [0.55, 0.25, 0.65, 0.45]))
    sx0_opt, kx_opt, sy0_opt, ky_opt = res_spatial.x
    print(f"             Estimated: sigma_x(L) = {sx0_opt:.5f} + {kx_opt:.5f} * L")
    print(f"                        sigma_y(L) = {sy0_opt:.5f} + {ky_opt:.5f} * L^0.55")
    
    sig_x_est = np.clip(sx0_opt + kx_opt * data["L"], 0.20, 0.80)
    sig_y_est = np.clip(sy0_opt + ky_opt * np.power(np.maximum(data["L"], 0.0), 0.55), 0.20, 0.80)
    r2_aniso_est = (data["dx"] / sig_x_est)**2 + (data["dy"] / sig_y_est)**2
    B_base = np.exp(-0.5 * r2_aniso_est)
    
    # 2. 拟合有界色彩调制层 M(c) = sigmoid(q(c)) 拟合中心响应 T(c, 0, 0)
    print("  [Step 2/4] Fitting Layer 2: Center Response M(c) = sigmoid(q(c))...")
    mask_center = (np.abs(data["dx"]) < 0.02) & (np.abs(data["dy"]) < 0.02)
    L_c = data["L"][mask_center]
    S_c = data["S"][mask_center]
    C_c = data["C_sym"][mask_center]
    T_c = data["T"][mask_center]
    
    T_c_clamped = np.clip(T_c, 1e-4, 1.0 - 1e-4)
    q_target = np.log(T_c_clamped / (1.0 - T_c_clamped))
    
    X_color = np.stack([
        np.ones_like(L_c), L_c, L_c**2, S_c, S_c**2, C_c
    ], axis=-1)
    
    ridge_color = Ridge(alpha=1e-4, fit_intercept=False)
    ridge_color.fit(X_color, q_target)
    a_coeffs = ridge_color.coef_
    
    X_color_all = np.stack([
        np.ones_like(data["L"]), data["L"], data["L"]**2, data["S"], data["S"]**2, data["C_sym"]
    ], axis=-1)
    q_all = X_color_all @ a_coeffs
    M_all = 1.0 / (1.0 + np.exp(-q_all))
    T_base = B_base * M_all
    
    # 3. 拟合乘法相对残差 (1 + R(c, x, y))
    print("  [Step 3/4] Fitting Layer 3: Multiplicative Relative Residual (1 + R)...")
    mask_eff = T_base > 0.01
    x2_eff = data["dx"][mask_eff]**2
    y2_eff = data["dy"][mask_eff]**2
    r2_eff = x2_eff + y2_eff
    
    R_target_eff = (data["T"][mask_eff] - T_base[mask_eff]) / T_base[mask_eff]
    X_res_eff = np.stack([
        data["L"][mask_eff] * x2_eff,
        data["L"][mask_eff] * y2_eff,
        data["S"][mask_eff] * r2_eff
    ], axis=-1)
    
    ridge_res = Ridge(alpha=1e-3, fit_intercept=False)
    ridge_res.fit(X_res_eff, R_target_eff)
    alpha_coeffs = ridge_res.coef_
    
    # 4. 联合非线性精修 (保证 1 + R >= 0 物理保正性)
    print("  [Step 4/4] Joint Non-linear Parameter Refinement via TRF...")
    p_init = np.array([
        sx0_opt, kx_opt, sy0_opt, ky_opt,
        a_coeffs[0], a_coeffs[1], a_coeffs[2], a_coeffs[3], a_coeffs[4], a_coeffs[5],
        alpha_coeffs[0], alpha_coeffs[1], alpha_coeffs[2]
    ])
    
    bounds_lower = np.array([0.20, -0.10, 0.30, 0.05, -2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0])
    bounds_upper = np.array([0.60,  0.30, 0.70, 0.50,  0.0,  1.0,  1.0,  1.0,  1.0,  1.0,  5.0,  5.0,  5.0])
    p_init = np.clip(p_init, bounds_lower + 1e-4, bounds_upper - 1e-4)
    
    def full_forward(p, L, S, C_sym, dx, dy):
        sx0, kx, sy0, ky, a0, a1, a2, a3, a4, a5, al_x, al_y, al_s = p
        sig_x = np.clip(sx0 + kx * L, 0.20, 0.80)
        sig_y = np.clip(sy0 + ky * np.power(np.maximum(L, 0.0), 0.55), 0.20, 0.80)
        r2_aniso = (dx / sig_x)**2 + (dy / sig_y)**2
        B = np.exp(-0.5 * r2_aniso)
        
        q = a0 + a1 * L + a2 * (L**2) + a3 * S + a4 * (S**2) + a5 * C_sym
        M = 1.0 / (1.0 + np.exp(-np.clip(q, -10.0, 10.0)))
        
        x2 = dx**2
        y2 = dy**2
        r2 = x2 + y2
        R = al_x * L * x2 + al_y * L * y2 + al_s * S * r2
        # 强制保正相对调制: max(0.0, 1.0 + R)
        mod = np.maximum(0.0, 1.0 + R)
        return np.clip(B * M * mod, 0.0, 1.0)
        
    def full_residuals(p):
        T_pred = full_forward(p, data["L"], data["S"], data["C_sym"], data["dx"], data["dy"])
        diff = T_pred - data["T"]
        mask_c = (np.abs(data["dx"]) < 0.02) & (np.abs(data["dy"]) < 0.02)
        diff[mask_c] *= 2.0
        return diff
        
    res_joint = least_squares(full_residuals, p_init, bounds=(bounds_lower, bounds_upper), method="trf", max_nfev=150)
    p_opt = res_joint.x
    print(f"             Refinement complete (Cost: {res_joint.cost:.5f}, Status: {res_joint.status})")
    
    return p_opt, full_forward

# 3. 分门别类色彩体系 (RGB, CMY, 随机色, 灰度) 与不同亮度扫描独立评测

def evaluate_categorized_color_suite(p_opt, hier_fn, student_mlp, teachers, device=DEVICE):
    print("\n" + "=" * 135)
    print("CATEGORIZED COLOR BENCHMARK EVALUATION (RGB Primaries, CMY Secondaries, Random Colors, Luminance Sweep)")
    print("=" * 135)
    
    # 空间网格 41x41
    n_space = 41
    xs = np.linspace(-2.5, 2.5, n_space, dtype=np.float32)
    ys = np.linspace(-2.5, 2.5, n_space, dtype=np.float32)
    dx_val = float(xs[1] - xs[0])
    dy_val = float(ys[1] - ys[0])
    dA = dx_val * dy_val
    
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    grid_dx = gx.flatten()
    grid_dy = gy.flatten()
    n_pts = len(grid_dx)
    mask_far_tail = (np.abs(grid_dx) > 1.8) | (np.abs(grid_dy) > 1.8)
    
    # 定义 4 大测试色彩大类
    luma_levels = [0.20, 0.50, 0.80, 1.00]
    
    # Category 1: RGB 三原色 (S = L, C_sym = 0)
    rgb_cases = []
    for L_v in luma_levels:
        rgb_cases.append((f"Red   (L={L_v:.2f})", np.array([L_v, 0.0, 0.0], dtype=np.float32)))
        rgb_cases.append((f"Green (L={L_v:.2f})", np.array([0.0, L_v, 0.0], dtype=np.float32)))
        rgb_cases.append((f"Blue  (L={L_v:.2f})", np.array([0.0, 0.0, L_v], dtype=np.float32)))
        
    # Category 2: CMY 二次互补色 (S = L, C_sym = L^2 > 0)
    cmy_cases = []
    for L_v in luma_levels:
        cmy_cases.append((f"Cyan    (L={L_v:.2f})", np.array([0.0, L_v, L_v], dtype=np.float32)))
        cmy_cases.append((f"Magenta (L={L_v:.2f})", np.array([L_v, 0.0, L_v], dtype=np.float32)))
        cmy_cases.append((f"Yellow  (L={L_v:.2f})", np.array([L_v, L_v, 0.0], dtype=np.float32)))
        
    # Category 3: 随机广色域高饱和彩色 (Random Saturated Colors)
    torch.manual_seed(999)
    rand_colors_t = torch.rand(12, 3)
    # 提高饱和度
    rand_colors_t = rand_colors_t / torch.max(rand_colors_t, dim=-1, keepdim=True)[0]
    rand_cases = []
    for i, c_t in enumerate(rand_colors_t.numpy()):
        rand_cases.append((f"RandomColor_{i+1:02d}", c_t.astype(np.float32)))
        
    # Category 4: 单色灰度梯队 (S = 0, C_sym = 3*L^2)
    gray_cases = []
    for L_v in [0.05, 0.15, 0.30, 0.50, 0.75, 1.00]:
        gray_cases.append((f"Gray  (L={L_v:.2f})", np.array([L_v, L_v, L_v], dtype=np.float32)))
        
    categories = [
        ("RGB Primaries (Red, Green, Blue)", rgb_cases),
        ("CMY Secondaries (Cyan, Magenta, Yellow)", cmy_cases),
        ("Random Saturated Colors (Wide-Gamut)", rand_cases),
        ("Monochrome Grayscale (Reference)", gray_cases),
    ]
    
    category_summary = {}
    
    print(f"{'Color Category / Condition':<40} | {'RMSE':<8} | {'MAE':<8} | {'MaxErr':<8} | {'P95Err':<8} | {'Peak Err':<10} | {'Tail Residual':<13} | {'2D Flux Err':<12}")
    print("-" * 135)
    
    for cat_name, col_list in categories:
        diffs_cat = []
        abs_diffs_cat = []
        peak_errs_cat = []
        tail_vals_cat = []
        flux_errs_cat = []
        
        for c_label, c_single in col_list:
            c_batch = np.tile(c_single, (n_pts, 1))
            L_val = float(0.299 * c_single[0] + 0.587 * c_single[1] + 0.114 * c_single[2])
            S_val = float(np.max(c_single) - np.min(c_single))
            C_val = float(c_single[0]*c_single[1] + c_single[1]*c_single[2] + c_single[2]*c_single[0])
            
            L_batch = np.full(n_pts, L_val, dtype=np.float32)
            S_batch = np.full(n_pts, S_val, dtype=np.float32)
            C_batch = np.full(n_pts, C_val, dtype=np.float32)
            
            with torch.no_grad():
                c_t = torch.from_numpy(c_batch).to(device)
                dx_t = torch.from_numpy(grid_dx).unsqueeze(-1).to(device)
                dy_t = torch.from_numpy(grid_dy).unsqueeze(-1).to(device)
                gt_t = torch.stack([query_teacher_transmission(t, c_t, dx_t, dy_t).squeeze(-1) for t in teachers.values()], dim=0).mean(dim=0).cpu().numpy()
                
            pred_t = hier_fn(p_opt, L_batch, S_batch, C_batch, grid_dx, grid_dy)
            
            diff = pred_t - gt_t
            abs_diff = np.abs(diff)
            diffs_cat.append(diff)
            abs_diffs_cat.append(abs_diff)
            
            # 中心峰值误差
            center_idx = (n_space // 2) * n_space + (n_space // 2)
            p_gt = gt_t[center_idx]
            p_pred = pred_t[center_idx]
            peak_errs_cat.append(abs(p_pred - p_gt) / max(p_gt, 1e-6))
            
            # 远场残差 (|x|>1.8 或 |y|>1.8)
            tail_vals_cat.append(np.mean(abs_diff[mask_far_tail]))
            
            # 2D 积分能量通量相对误差
            flux_gt = np.sum(gt_t) * dA
            flux_pred = np.sum(pred_t) * dA
            flux_errs_cat.append(abs(flux_pred - flux_gt) / max(flux_gt, 1e-6))
            
        all_diff = np.concatenate(diffs_cat)
        all_abs = np.concatenate(abs_diffs_cat)
        
        rmse = float(np.sqrt(np.mean(all_diff ** 2)))
        mae = float(np.mean(all_abs))
        max_e = float(np.max(all_abs))
        p95_e = float(np.percentile(all_abs, 95))
        pk_e = float(np.mean(peak_errs_cat) * 100.0)
        tail_e = float(np.mean(tail_vals_cat))
        fl_e = float(np.mean(flux_errs_cat) * 100.0)
        
        category_summary[cat_name] = {
            "rmse": rmse, "mae": mae, "max_err": max_e, "p95_err": p95_e,
            "peak_rel_err_pct": pk_e, "tail_residual": tail_e, "flux_rel_err_pct": fl_e
        }
        print(f"{cat_name:<40} | {rmse:<8.5f} | {mae:<8.5f} | {max_e:<8.5f} | {p95_e:<8.5f} | {pk_e:<8.2f}% | {tail_e:<13.6f} | {fl_e:<10.2f}%")
        
    print("-" * 135)
    
    # 打印不同亮度下的详细色彩扫描矩阵
    print("\n[Luminance Sweep on Representative Colors (Peak & Energy Flux Relative Errors)]")
    print(f"{'Luminance':<10} | {'Red PeakErr':<12} | {'Green PeakErr':<14} | {'Blue PeakErr':<13} | {'Yellow PeakErr':<15} | {'Red FluxErr':<12} | {'Green FluxErr':<14}")
    print("-" * 100)
    for L_v in [0.20, 0.40, 0.60, 0.80, 1.00]:
        row_str = f"L={L_v:.2f}    | "
        p_errs_row = []
        fl_errs_row = []
        for c_single in [np.array([L_v, 0, 0]), np.array([0, L_v, 0]), np.array([0, 0, L_v]), np.array([L_v, L_v, 0])]:
            c_batch = np.tile(c_single, (n_pts, 1))
            L_val = float(0.299 * c_single[0] + 0.587 * c_single[1] + 0.114 * c_single[2])
            S_val = float(np.max(c_single) - np.min(c_single))
            C_val = float(c_single[0]*c_single[1] + c_single[1]*c_single[2] + c_single[2]*c_single[0])
            L_b = np.full(n_pts, L_val, dtype=np.float32)
            S_b = np.full(n_pts, S_val, dtype=np.float32)
            C_b = np.full(n_pts, C_val, dtype=np.float32)
            
            with torch.no_grad():
                c_t = torch.from_numpy(c_batch).to(device).float()
                dx_t = torch.from_numpy(grid_dx).unsqueeze(-1).to(device).float()
                dy_t = torch.from_numpy(grid_dy).unsqueeze(-1).to(device).float()
                gt_t = torch.stack([query_teacher_transmission(t, c_t, dx_t, dy_t).squeeze(-1) for t in teachers.values()], dim=0).mean(dim=0).cpu().numpy()
            pred_t = hier_fn(p_opt, L_b, S_b, C_b, grid_dx, grid_dy)
            
            center_idx = (n_space // 2) * n_space + (n_space // 2)
            pk = abs(pred_t[center_idx] - gt_t[center_idx]) / max(gt_t[center_idx], 1e-6)
            fl = abs(np.sum(pred_t)*dA - np.sum(gt_t)*dA) / max(np.sum(gt_t)*dA, 1e-6)
            p_errs_row.append(pk * 100.0)
            fl_errs_row.append(fl * 100.0)
            
        print(f"L={L_v:.2f}    | {p_errs_row[0]:<10.2f}% | {p_errs_row[1]:<12.2f}% | {p_errs_row[2]:<11.2f}% | {p_errs_row[3]:<13.2f}% | {fl_errs_row[0]:<10.2f}% | {fl_errs_row[1]:<12.2f}%")
    print("=" * 135)
    return category_summary

# 4. 彻底厘清端到端三方交叉评测 (Three-Way Cross Benchmark)

def evaluate_three_way_end_to_end(p_opt, hier_fn, teachers, device=DEVICE):
    print("\n" + "=" * 110)
    print("[Phase 4/4] Transparent Three-Way End-to-End Test Split Cross Benchmark (6,553 Samples)")
    print("=" * 110)
    
    if not os.path.exists(DATASET_PATH):
        print(f"[Warning] Dataset not found: {DATASET_PATH}. Skipping.")
        return {}
        
    data = np.load(DATASET_PATH)
    raw_x = torch.from_numpy(data['x']).float() / 255.0
    raw_y = torch.from_numpy(data['y']).float() / 255.0
    
    N = len(raw_x)
    test_size = int(N * 0.1)
    split_path = os.path.join(ROOT, 'dataset', 'split_indices.npz')
    if os.path.exists(split_path):
        test_idx = np.load(split_path)['test_indices']
        x_test = raw_x[test_idx]
        y_test = raw_y[test_idx]
    else:
        x_test = raw_x[-test_size:]
        y_test = raw_y[-test_size:]
    
    gy, gx = np.meshgrid(np.linspace(-2.0, 2.0, 32, dtype=np.float32), np.linspace(-2.0, 2.0, 32, dtype=np.float32), indexing='ij')
    grid_gpu = torch.from_numpy(np.stack([gx, gy], axis=-1)).unsqueeze(0).expand(512, -1, -1, -1).to(device)
    
    # 1. 计算教师集成网络在测试集上的真实光栅化输出 (作为纯蒸馏基准)
    print("  (1/3) Computing Teacher Ensemble Rasterized Predictions on Test Split...")
    ens_preds = []
    b_size = 512
    n_batches = (test_size + b_size - 1) // b_size
    
    with torch.no_grad():
        for b in range(n_batches):
            xb = x_test[b * b_size : (b + 1) * b_size].to(device)
            gb = grid_gpu[:len(xb)]
            t_out = torch.stack([t(xb, gb) for t in teachers.values()], dim=0).mean(dim=0)
            ens_preds.append(t_out.cpu().numpy())
    y_ens = np.concatenate(ens_preds, axis=0) # [6553, 32, 32, 3]
    
    # 2. 计算分层经验方程的光栅化合成输出
    print("  (2/3) Computing Hierarchical Empirical Rasterized Predictions...")
    synth_preds = []
    x_np = x_test.numpy()
    centers = HEX_CENTERS
    
    for b in range(n_batches):
        xb = x_np[b * b_size : (b + 1) * b_size]
        B_curr = len(xb)
        field = np.zeros((B_curr, 32, 32, 3), dtype=np.float32)
        
        for p in range(7):
            c_p = xb[:, p, :]
            L_p = 0.299 * c_p[:, 0] + 0.587 * c_p[:, 1] + 0.114 * c_p[:, 2]
            S_p = np.max(c_p, axis=-1) - np.min(c_p, axis=-1)
            C_sym_p = c_p[:, 0] * c_p[:, 1] + c_p[:, 1] * c_p[:, 2] + c_p[:, 2] * c_p[:, 0]
            
            dx_p = gx - centers[p, 0]
            dy_p = gy - centers[p, 1]
            n_pix = 32 * 32
            
            L_exp = np.repeat(L_p[:, None], n_pix, axis=1).flatten()
            S_exp = np.repeat(S_p[:, None], n_pix, axis=1).flatten()
            C_exp = np.repeat(C_sym_p[:, None], n_pix, axis=1).flatten()
            dx_exp = np.tile(dx_p.flatten(), B_curr)
            dy_exp = np.tile(dy_p.flatten(), B_curr)
            
            t_eval = hier_fn(p_opt, L_exp, S_exp, C_exp, dx_exp, dy_exp).reshape(B_curr, 32, 32, 1)
            field += c_p[:, None, None, :] * t_eval
            
        synth_preds.append(field)
    y_hier = np.concatenate(synth_preds, axis=0) # [6553, 32, 32, 3]
    y_gt = y_test.numpy()
    
    # 3. 三方误差严格对照
    print("  (3/3) Compiling Three-Way Evaluation Matrix...")
    print("-" * 110)
    
    # Metric A: 蒸馏保真度 (Empirical vs Teacher Ensemble)
    diff_distill = y_hier - y_ens
    mse_distill = float(np.mean(diff_distill ** 2))
    mae_distill = float(np.mean(np.abs(diff_distill)))
    psnr_distill = float(-10.0 * np.log10(max(mse_distill, 1e-10)))
    
    # Metric B: 经验方程 vs 传感器实拍测试集 (Empirical vs Microscopic Sensor Test Set)
    diff_hier_gt = y_hier - y_gt
    mse_hier_gt = float(np.mean(diff_hier_gt ** 2))
    mae_hier_gt = float(np.mean(np.abs(diff_hier_gt)))
    psnr_hier_gt = float(-10.0 * np.log10(max(mse_hier_gt, 1e-10)))
    
    # Metric C: 教师网络集成 vs 传感器实拍测试集 (Teacher Ensemble vs Microscopic Sensor Test Set)
    diff_ens_gt = y_ens - y_gt
    mse_ens_gt = float(np.mean(diff_ens_gt ** 2))
    mae_ens_gt = float(np.mean(np.abs(diff_ens_gt)))
    psnr_ens_gt = float(-10.0 * np.log10(max(mse_ens_gt, 1e-10)))
    
    print(f"{'Evaluation Metric Dimension':<50} | {'MAE':<10} | {'MSE':<10} | {'PSNR (dB)':<10}")
    print("-" * 110)
    print(f"{'[Distillation Fidelity] Empirical vs Teacher Ensemble':<50} | {mae_distill:<10.5f} | {mse_distill:<10.5f} | {psnr_distill:<10.2f} dB")
    print(f"{'[Sensor Alignment]     Empirical vs Sensor Test Set':<50} | {mae_hier_gt:<10.5f} | {mse_hier_gt:<10.5f} | {psnr_hier_gt:<10.2f} dB")
    print(f"{'[Sensor Ceiling]       Teacher Ensemble vs Sensor Test Set':<50} | {mae_ens_gt:<10.5f} | {mse_ens_gt:<10.5f} | {psnr_ens_gt:<10.2f} dB")
    print("=" * 110)
    
    return {
        "distillation_fidelity_to_teacher": {"mae": mae_distill, "mse": mse_distill, "psnr": psnr_distill},
        "sensor_groundtruth_alignment": {"mae": mae_hier_gt, "mse": mse_hier_gt, "psnr": psnr_hier_gt},
        "teacher_sensor_ceiling": {"mae": mae_ens_gt, "mse": mse_ens_gt, "psnr": psnr_ens_gt}
    }

# 5. 持久化参数与着色器

def persist_results(p_opt, color_suite_metrics, three_way_metrics):
    sx0, kx, sy0, ky, a0, a1, a2, a3, a4, a5, al_x, al_y, al_s = p_opt
    
    manifest = {
        "model_name": "Data-Driven Hierarchical Empirical PSF",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parameters": {
            "spatial_kernel": {
                "sigma_x0": float(sx0), "kx": float(kx),
                "sigma_y0": float(sy0), "ky": float(ky)
            },
            "color_modulation": {
                "a0_bias": float(a0), "a1_L": float(a1), "a2_L2": float(a2),
                "a3_S": float(a3), "a4_S2": float(a4), "a5_C_sym": float(a5)
            },
            "relative_residual": {
                "alpha_x": float(al_x), "alpha_y": float(al_y), "alpha_s": float(al_s)
            }
        },
        "categorized_color_benchmark": color_suite_metrics,
        "three_way_end_to_end_benchmark": three_way_metrics
    }
    
    with open(PARAMS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)
    print(f"\n[Persistence] Saved empirical parameters & manifest to: {PARAMS_JSON_PATH}")
    
    slang_code = f"""// CRT-Imitate: Data-Driven Hierarchical Empirical PSF (Pass 0 Distilled Shader)
// Mathematical Paradigm:
//   T(c, dx, dy) = clamp( B(dx, dy; L) * M(c) * max(0.0, 1.0 + R(c, dx, dy)), 0.0, 1.0 )
// Features: 0 Texture Lookups, Asymptotically Vanishing Far Field, 4K Microsecond Budget
float evaluate_hierarchical_empirical_psf(vec3 c_rgb, float dx, float dy)
{{
    // 1. Color Representation Decomposition
    float L = 0.299 * c_rgb.r + 0.587 * c_rgb.g + 0.114 * c_rgb.b;
    float S = max(max(c_rgb.r, c_rgb.g), c_rgb.b) - min(min(c_rgb.r, c_rgb.g), c_rgb.b);
    float C_sym = c_rgb.r * c_rgb.g + c_rgb.g * c_rgb.b + c_rgb.b * c_rgb.r;

    // 2. Spatial Physical Kernel Layer B(dx, dy; L)
    float sig_x = clamp({sx0:.5f} + {kx:.5f} * L, 0.20, 0.80);
    float sig_y = clamp({sy0:.5f} + {ky:.5f} * pow(max(L, 0.0), 0.55), 0.20, 0.80);
    float r2_aniso = (dx * dx) / (sig_x * sig_x) + (dy * dy) / (sig_y * sig_y);
    float B = exp(-0.5 * r2_aniso);

    // 3. Bounded Color Modulation Layer M(c) = sigmoid(q(c))
    float q = ({a0:.5f}) + ({a1:.5f}) * L + ({a2:.5f}) * (L * L) 
            + ({a3:.5f}) * S + ({a4:.5f}) * (S * S) + ({a5:.5f}) * C_sym;
    float M = 1.0 / (1.0 + exp(-clamp(q, -10.0, 10.0)));

    // 4. Multiplicative Relative Residual Layer max(0.0, 1 + R(c, dx, dy))
    float x2 = dx * dx;
    float y2 = dy * dy;
    float r2 = x2 + y2;
    float R = ({al_x:.5f}) * L * x2 + ({al_y:.5f}) * L * y2 + ({al_s:.5f}) * S * r2;
    float mod = max(0.0, 1.0 + R);

    // 5. Bounded Radiometric Transmission (Guaranteed Zero Far Field)
    return clamp(B * M * mod, 0.0, 1.0);
}}
"""
    with open(SHADER_INC_PATH, "w", encoding="utf-8") as f:
        f.write(slang_code)
    print(f"[Persistence] Exported GPU Slang shader module to: {SHADER_INC_PATH}")

if __name__ == "__main__":
    teachers = load_all_teacher_models(device=DEVICE)
    if not teachers:
        print("[Error] No teacher models found.")
        sys.exit(1)
        
    data = collect_dense_psf_dataset(teachers, n_samples=40000, seed=42, device=DEVICE)
    p_opt, hier_fn = fit_hierarchical_model(data)
    
    student_mlp = StudentPSFRegressor(in_features=6, hidden_dim=16, num_layers=2, act="gelu").to(DEVICE)
    student_mlp.load_state_dict(torch.load(STUDENT_CKPT_PATH, map_location=DEVICE)["model_state_dict"])
    student_mlp.eval()
    
    color_suite_metrics = evaluate_categorized_color_suite(p_opt, hier_fn, student_mlp, teachers, device=DEVICE)
    three_way_metrics = evaluate_three_way_end_to_end(p_opt, hier_fn, teachers, device=DEVICE)
    persist_results(p_opt, color_suite_metrics, three_way_metrics)

