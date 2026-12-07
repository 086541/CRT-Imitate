"""

CRT-Imitate: Rigorous Ablation Study & Orthogonal Slice Verification for S & C_sym

Addresses reviewer / user requirement:
1. Orthogonal controlled slice: Fixed L, Sweep S
2. Orthogonal controlled slice: Fixed L and Fixed S, Sweep C_sym
3. Full ablation:
   - Full Model (L, S, C_sym)
   - Without S (L, C_sym only)
   - Without C_sym (L, S only)
   - Luma-Only Baseline (L only)
4. Quantified Delta Error:
   Delta E_S = E_{without S} - E_{full}
   Delta E_C = E_{without C_sym} - E_{full}
   Delta E_luma = E_{luma-only} - E_{full}

"""

import os
import sys
import json
import time
import numpy as np
import torch
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge

# 引入主工程模块
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from train import CRTDynamicPSFNet
from fit_empirical import (
    load_all_teacher_models,
    collect_dense_psf_dataset,
    query_teacher_transmission,
    DEVICE,
    PARAMS_JSON_PATH
)

OUTPUT_ABLATION_JSON = os.path.join(ROOT, "checkpoints", "sc_ablation_results.json")

# 1. 严格正交受控切片色彩生成器 (Orthogonal Color Slice Generators)

def generate_fixed_L_sweep_S(L_target=0.50, n_steps=18):
    """
    固定亮度 L = L_target，严格保持 0.299 R + 0.587 G + 0.114 B = L_target
    沿着 Red-Cyan, Green-Magenta, Blue-Yellow 射线扫描饱和度 S
    """
    colors = []
    # 灰度基准点
    c_gray = np.array([L_target, L_target, L_target], dtype=np.float32)
    
    # 射线定义: 方向向量与 [0.299, 0.587, 0.114] 内积为 0
    # Ray 1: Red-Cyan axis
    # Delta R > 0, Delta G = Delta B = k Delta R -> 0.299 + 0.701 k = 0 -> k = -0.299 / 0.701
    k_rc = -0.299 / 0.701
    v_rc = np.array([1.0, k_rc, k_rc], dtype=np.float32)
    lam_rc_max = min((1.0 - L_target) / v_rc[0], (0.0 - L_target) / v_rc[1])
    
    # Ray 2: Green-Magenta axis
    # Delta G > 0, Delta R = Delta B = k Delta G -> 0.587 + 0.413 k = 0 -> k = -0.587 / 0.413
    k_gm = -0.587 / 0.413
    v_gm = np.array([k_gm, 1.0, k_gm], dtype=np.float32)
    lam_gm_max = min((1.0 - L_target) / v_gm[1], (0.0 - L_target) / v_gm[0])
    
    # Ray 3: Blue-Yellow axis
    # Delta B > 0, Delta R = Delta G = k Delta B -> 0.114 + 0.886 k = 0 -> k = -0.114 / 0.886
    k_by = -0.114 / 0.886
    v_by = np.array([k_by, k_by, 1.0], dtype=np.float32)
    lam_by_max = min((1.0 - L_target) / v_by[2], (0.0 - L_target) / v_by[0])
    
    # 采样
    for label, v_dir, lam_max in [("RedRay", v_rc, lam_rc_max), ("GreenRay", v_gm, lam_gm_max), ("BlueRay", v_by, lam_by_max)]:
        for lam in np.linspace(0.0, lam_max * 0.98, n_steps // 3):
            c = c_gray + lam * v_dir
            c = np.clip(c, 0.0, 1.0)
            colors.append((f"{label}_S={np.max(c)-np.min(c):.2f}", c.astype(np.float32)))
            
    return colors

def generate_fixed_LS_sweep_Csym(L_target=0.45, S_target=0.40, n_steps=16):
    """
    固定亮度 L = L_target 且固定饱和度 S = S_target
    在保持 L, S 严格恒定的条件下，改变颜色组合以改变 C_sym = RG + GB + BR
    """
    colors = []
    # 分支 1: R 为最大值, B 为最小值 -> B = R - S, R - S <= G <= R
    # L = 0.299 R + 0.587 G + 0.114 (R - S) = 0.413 R + 0.587 G - 0.114 S = L_target
    # G(R) = (L_target + 0.114 S_target - 0.413 R) / 0.587
    # 约束条件: R - S <= G <= R
    R_min = L_target + 0.114 * S_target
    R_max = L_target + 0.701 * S_target
    
    R_vals = np.linspace(R_min + 1e-4, R_max - 1e-4, n_steps // 2)
    for R in R_vals:
        G = (L_target + 0.114 * S_target - 0.413 * R) / 0.587
        B = R - S_target
        c = np.array([R, G, B], dtype=np.float32)
        c = np.clip(c, 0.0, 1.0)
        c_sym = float(c[0]*c[1] + c[1]*c[2] + c[2]*c[0])
        colors.append((f"R_max_Csym={c_sym:.3f}", c))
        
    # 分支 2: G 为最大值, B 为最小值 -> B = G - S, G - S <= R <= G
    # L = 0.299 R + 0.587 G + 0.114 (G - S) = 0.299 R + 0.701 G - 0.114 S = L_target
    # R(G) = (L_target + 0.114 S_target - 0.701 G) / 0.299
    # 约束条件: G - S <= R <= G
    G_min = (L_target + 0.114 * S_target) / 1.0 # 当 R = G 时
    G_max = (L_target + 0.114 * S_target + 0.299 * S_target) / 1.0 # 当 R = G - S 时
    
    G_vals = np.linspace(G_min + 1e-4, G_max - 1e-4, n_steps // 2)
    for G in G_vals:
        R = (L_target + 0.114 * S_target - 0.701 * G) / 0.299
        B = G - S_target
        c = np.array([R, G, B], dtype=np.float32)
        c = np.clip(c, 0.0, 1.0)
        c_sym = float(c[0]*c[1] + c[1]*c[2] + c[2]*c[0])
        colors.append((f"G_max_Csym={c_sym:.3f}", c))
        
    return colors

# 2. 四大消融模型独立拟合器 (Independent Ablation Fitters)

def fit_ablation_models(data):
    """
    在完全相同的高密度数据集上，独立拟合 4 套最优消融模型：
    1. Full Model (L, S, C_sym)
    2. Without S (L, C_sym only)
    3. Without C_sym (L, S only)
    4. Luma-Only Baseline (L only)
    """
    print("\n" + "=" * 90)
    print("Fitting 4 Independent Ablation Models on 40,000 Phase-Space Points...")
    print("=" * 90)
    
    # 空间核统一由条件归一化剖面拟合
    T_tilde = np.clip(data["T"] / np.maximum(data["T_center"], 1e-4), 0.0, 1.0)
    mask_eff = data["T"] > 0.02
    
    def kernel_loss(p):
        sx0, kx, sy0, ky = p
        sig_x = np.clip(sx0 + kx * data["L"], 0.20, 0.80)
        sig_y = np.clip(sy0 + ky * np.power(np.maximum(data["L"], 0.0), 0.55), 0.20, 0.80)
        r2 = (data["dx"] / sig_x)**2 + (data["dy"] / sig_y)**2
        B = np.exp(-0.5 * r2)
        return (B - T_tilde).flatten()
        
    res_k = least_squares(kernel_loss, [0.38, 0.05, 0.49, 0.20],
                          bounds=([0.25, -0.05, 0.35, 0.05], [0.55, 0.25, 0.65, 0.45]), method="trf")
    sx0_opt, kx_opt, sy0_opt, ky_opt = res_k.x
    print(f"  [Spatial Kernel B(x,y;L)] Shared across models: sx0={sx0_opt:.4f}, kx={kx_opt:.4f}, sy0={sy0_opt:.4f}, ky={ky_opt:.4f}")
    
    # 计算 B_all
    sig_x_all = np.clip(sx0_opt + kx_opt * data["L"], 0.20, 0.80)
    sig_y_all = np.clip(sy0_opt + ky_opt * np.power(np.maximum(data["L"], 0.0), 0.55), 0.20, 0.80)
    B_all = np.exp(-0.5 * ((data["dx"] / sig_x_all)**2 + (data["dy"] / sig_y_all)**2))
    
    # 中心点数据
    mask_c = (np.abs(data["dx"]) < 0.01) & (np.abs(data["dy"]) < 0.01)
    T_c = np.clip(data["T"][mask_c], 1e-4, 1.0 - 1e-4)
    q_target_c = np.log(T_c / (1.0 - T_c))
    L_c = data["L"][mask_c]
    S_c = data["S"][mask_c]
    C_c = data["C_sym"][mask_c]
    
    models = {}
    

    # Model 1: Full Model (L, S, C_sym)

    print("  -> Fitting [1/4] Full Model (L, S, C_sym)...")
    X_c_full = np.stack([np.ones_like(L_c), L_c, L_c**2, S_c, S_c**2, C_c], axis=-1)
    ridge_full = Ridge(alpha=1e-3, fit_intercept=False).fit(X_c_full, q_target_c)
    a_full = ridge_full.coef_
    
    q_all_full = a_full[0] + a_full[1]*data["L"] + a_full[2]*(data["L"]**2) + a_full[3]*data["S"] + a_full[4]*(data["S"]**2) + a_full[5]*data["C_sym"]
    M_all_full = 1.0 / (1.0 + np.exp(-np.clip(q_all_full, -10.0, 10.0)))
    base_full = B_all * M_all_full
    R_target = (data["T"] - base_full) / np.maximum(base_full, 1e-3)
    
    X_res_full = np.stack([
        data["L"][mask_eff] * (data["dx"][mask_eff]**2),
        data["L"][mask_eff] * (data["dy"][mask_eff]**2),
        data["S"][mask_eff] * (data["dx"][mask_eff]**2 + data["dy"][mask_eff]**2)
    ], axis=-1)
    ridge_res_full = Ridge(alpha=1e-3, fit_intercept=False).fit(X_res_full, R_target[mask_eff])
    al_full = ridge_res_full.coef_
    
    p_init_full = np.array([*a_full, *al_full])
    def fwd_full(p, L, S, C, dx, dy):
        a0, a1, a2, a3, a4, a5, al_x, al_y, al_s = p
        sig_x = np.clip(sx0_opt + kx_opt * L, 0.20, 0.80)
        sig_y = np.clip(sy0_opt + ky_opt * np.power(np.maximum(L, 0.0), 0.55), 0.20, 0.80)
        B = np.exp(-0.5 * ((dx / sig_x)**2 + (dy / sig_y)**2))
        q = a0 + a1 * L + a2 * (L**2) + a3 * S + a4 * (S**2) + a5 * C
        M = 1.0 / (1.0 + np.exp(-np.clip(q, -10.0, 10.0)))
        R = al_x * L * (dx**2) + al_y * L * (dy**2) + al_s * S * (dx**2 + dy**2)
        return np.clip(B * M * np.maximum(0.0, 1.0 + R), 0.0, 1.0)
    
    res_opt_full = least_squares(lambda p: fwd_full(p, data["L"], data["S"], data["C_sym"], data["dx"], data["dy"]) - data["T"],
                                 p_init_full, method="trf", max_nfev=100)
    models["Full"] = {"params": res_opt_full.x, "fn": fwd_full}

    # Model 2: Without S (L, C_sym only)

    print("  -> Fitting [2/4] Ablation: Without S (L, C_sym only)...")
    X_c_noS = np.stack([np.ones_like(L_c), L_c, L_c**2, C_c], axis=-1)
    ridge_noS = Ridge(alpha=1e-3, fit_intercept=False).fit(X_c_noS, q_target_c)
    a_noS = ridge_noS.coef_
    
    q_all_noS = a_noS[0] + a_noS[1]*data["L"] + a_noS[2]*(data["L"]**2) + a_noS[3]*data["C_sym"]
    M_all_noS = 1.0 / (1.0 + np.exp(-np.clip(q_all_noS, -10.0, 10.0)))
    base_noS = B_all * M_all_noS
    R_target_noS = (data["T"] - base_noS) / np.maximum(base_noS, 1e-3)
    
    X_res_noS = np.stack([
        data["L"][mask_eff] * (data["dx"][mask_eff]**2),
        data["L"][mask_eff] * (data["dy"][mask_eff]**2)
    ], axis=-1)
    ridge_res_noS = Ridge(alpha=1e-3, fit_intercept=False).fit(X_res_noS, R_target_noS[mask_eff])
    al_noS = ridge_res_noS.coef_
    
    p_init_noS = np.array([*a_noS, *al_noS])
    def fwd_noS(p, L, S, C, dx, dy):
        a0, a1, a2, a5, al_x, al_y = p
        sig_x = np.clip(sx0_opt + kx_opt * L, 0.20, 0.80)
        sig_y = np.clip(sy0_opt + ky_opt * np.power(np.maximum(L, 0.0), 0.55), 0.20, 0.80)
        B = np.exp(-0.5 * ((dx / sig_x)**2 + (dy / sig_y)**2))
        q = a0 + a1 * L + a2 * (L**2) + a5 * C
        M = 1.0 / (1.0 + np.exp(-np.clip(q, -10.0, 10.0)))
        R = al_x * L * (dx**2) + al_y * L * (dy**2)
        return np.clip(B * M * np.maximum(0.0, 1.0 + R), 0.0, 1.0)
        
    res_opt_noS = least_squares(lambda p: fwd_noS(p, data["L"], data["S"], data["C_sym"], data["dx"], data["dy"]) - data["T"],
                                p_init_noS, method="trf", max_nfev=100)
    models["Without_S"] = {"params": res_opt_noS.x, "fn": fwd_noS}

    # Model 3: Without C_sym (L, S only)

    print("  -> Fitting [3/4] Ablation: Without C_sym (L, S only)...")
    X_c_noC = np.stack([np.ones_like(L_c), L_c, L_c**2, S_c, S_c**2], axis=-1)
    ridge_noC = Ridge(alpha=1e-3, fit_intercept=False).fit(X_c_noC, q_target_c)
    a_noC = ridge_noC.coef_
    
    q_all_noC = a_noC[0] + a_noC[1]*data["L"] + a_noC[2]*(data["L"]**2) + a_noC[3]*data["S"] + a_noC[4]*(data["S"]**2)
    M_all_noC = 1.0 / (1.0 + np.exp(-np.clip(q_all_noC, -10.0, 10.0)))
    base_noC = B_all * M_all_noC
    R_target_noC = (data["T"] - base_noC) / np.maximum(base_noC, 1e-3)
    
    X_res_noC = np.stack([
        data["L"][mask_eff] * (data["dx"][mask_eff]**2),
        data["L"][mask_eff] * (data["dy"][mask_eff]**2),
        data["S"][mask_eff] * (data["dx"][mask_eff]**2 + data["dy"][mask_eff]**2)
    ], axis=-1)
    ridge_res_noC = Ridge(alpha=1e-3, fit_intercept=False).fit(X_res_noC, R_target_noC[mask_eff])
    al_noC = ridge_res_noC.coef_
    
    p_init_noC = np.array([*a_noC, *al_noC])
    def fwd_noC(p, L, S, C, dx, dy):
        a0, a1, a2, a3, a4, al_x, al_y, al_s = p
        sig_x = np.clip(sx0_opt + kx_opt * L, 0.20, 0.80)
        sig_y = np.clip(sy0_opt + ky_opt * np.power(np.maximum(L, 0.0), 0.55), 0.20, 0.80)
        B = np.exp(-0.5 * ((dx / sig_x)**2 + (dy / sig_y)**2))
        q = a0 + a1 * L + a2 * (L**2) + a3 * S + a4 * (S**2)
        M = 1.0 / (1.0 + np.exp(-np.clip(q, -10.0, 10.0)))
        R = al_x * L * (dx**2) + al_y * L * (dy**2) + al_s * S * (dx**2 + dy**2)
        return np.clip(B * M * np.maximum(0.0, 1.0 + R), 0.0, 1.0)
        
    res_opt_noC = least_squares(lambda p: fwd_noC(p, data["L"], data["S"], data["C_sym"], data["dx"], data["dy"]) - data["T"],
                                p_init_noC, method="trf", max_nfev=100)
    models["Without_Csym"] = {"params": res_opt_noC.x, "fn": fwd_noC}

    # Model 4: Luma-Only Baseline (L only)

    print("  -> Fitting [4/4] Ablation: Luma-Only Baseline (L only)...")
    X_c_luma = np.stack([np.ones_like(L_c), L_c, L_c**2], axis=-1)
    ridge_luma = Ridge(alpha=1e-3, fit_intercept=False).fit(X_c_luma, q_target_c)
    a_luma = ridge_luma.coef_
    
    q_all_luma = a_luma[0] + a_luma[1]*data["L"] + a_luma[2]*(data["L"]**2)
    M_all_luma = 1.0 / (1.0 + np.exp(-np.clip(q_all_luma, -10.0, 10.0)))
    base_luma = B_all * M_all_luma
    R_target_luma = (data["T"] - base_luma) / np.maximum(base_luma, 1e-3)
    
    X_res_luma = np.stack([
        data["L"][mask_eff] * (data["dx"][mask_eff]**2),
        data["L"][mask_eff] * (data["dy"][mask_eff]**2)
    ], axis=-1)
    ridge_res_luma = Ridge(alpha=1e-3, fit_intercept=False).fit(X_res_luma, R_target_luma[mask_eff])
    al_luma = ridge_res_luma.coef_
    
    p_init_luma = np.array([*a_luma, *al_luma])
    def fwd_luma(p, L, S, C, dx, dy):
        a0, a1, a2, al_x, al_y = p
        sig_x = np.clip(sx0_opt + kx_opt * L, 0.20, 0.80)
        sig_y = np.clip(sy0_opt + ky_opt * np.power(np.maximum(L, 0.0), 0.55), 0.20, 0.80)
        B = np.exp(-0.5 * ((dx / sig_x)**2 + (dy / sig_y)**2))
        q = a0 + a1 * L + a2 * (L**2)
        M = 1.0 / (1.0 + np.exp(-np.clip(q, -10.0, 10.0)))
        R = al_x * L * (dx**2) + al_y * L * (dy**2)
        return np.clip(B * M * np.maximum(0.0, 1.0 + R), 0.0, 1.0)
        
    res_opt_luma = least_squares(lambda p: fwd_luma(p, data["L"], data["S"], data["C_sym"], data["dx"], data["dy"]) - data["T"],
                                 p_init_luma, method="trf", max_nfev=100)
    models["Luma_Only"] = {"params": res_opt_luma.x, "fn": fwd_luma}

    return models

# 3. 跨测试集严密横向评测与消融增益计算 (Evaluation & Delta Computation)

def run_ablation_benchmark(models, teachers, device=DEVICE):
    print("\n" + "=" * 135)
    print("RUNNING COMPREHENSIVE ABLATION BENCHMARK ACROSS 6 EVALUATION SUITES")
    print("=" * 135)
    
    n_space = 41
    xs = np.linspace(-2.5, 2.5, n_space, dtype=np.float32)
    ys = np.linspace(-2.5, 2.5, n_space, dtype=np.float32)
    dA = float(xs[1] - xs[0]) * float(ys[1] - ys[0])
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    grid_dx = gx.flatten()
    grid_dy = gy.flatten()
    n_pts = len(grid_dx)
    center_idx = (n_space // 2) * n_space + (n_space // 2)
    
    # 1. RGB 原色
    rgb_suite = []
    for l_v in [0.25, 0.50, 0.75, 1.0]:
        rgb_suite.append((f"Red_{l_v}", np.array([l_v, 0, 0], dtype=np.float32)))
        rgb_suite.append((f"Green_{l_v}", np.array([0, l_v, 0], dtype=np.float32)))
        rgb_suite.append((f"Blue_{l_v}", np.array([0, 0, l_v], dtype=np.float32)))
        
    # 2. CMY 二次色
    cmy_suite = []
    for l_v in [0.25, 0.50, 0.75, 1.0]:
        cmy_suite.append((f"Cyan_{l_v}", np.array([0, l_v, l_v], dtype=np.float32)))
        cmy_suite.append((f"Magenta_{l_v}", np.array([l_v, 0, l_v], dtype=np.float32)))
        cmy_suite.append((f"Yellow_{l_v}", np.array([l_v, l_v, 0], dtype=np.float32)))
        
    # 3. 正交切片 1: 固定 L = 0.50 扫 S
    fixed_L_sweep_S_suite = generate_fixed_L_sweep_S(L_target=0.50, n_steps=18)
    
    # 4. 正交切片 2: 固定 L = 0.45 且 S = 0.40 扫 C_sym
    fixed_LS_sweep_C_suite = generate_fixed_LS_sweep_Csym(L_target=0.45, S_target=0.40, n_steps=16)
    
    # 5. 随机广色域高饱和色 (30 组)
    torch.manual_seed(777)
    rand_t = torch.rand(30, 3)
    rand_t = rand_t / torch.max(rand_t, dim=-1, keepdim=True)[0]
    rand_suite = [(f"RandColor_{i+1:02d}", c.numpy().astype(np.float32)) for i, c in enumerate(rand_t)]
    
    # 6. 单色灰度对照组
    gray_suite = [(f"Gray_{l_v:.2f}", np.array([l_v, l_v, l_v], dtype=np.float32)) for l_v in [0.1, 0.3, 0.5, 0.7, 0.9]]
    
    suites = [
        ("RGB Primaries (Red, Green, Blue)", rgb_suite),
        ("CMY Secondaries (Cyan, Magenta, Yellow)", cmy_suite),
        ("Orthogonal Slice: Fixed L=0.50, Sweep S", fixed_L_sweep_S_suite),
        ("Orthogonal Slice: Fixed L=0.45 & S=0.40, Sweep C_sym", fixed_LS_sweep_C_suite),
        ("Wide-Gamut Saturated Colors (30 Cases)", rand_suite),
        ("Monochrome Grayscale Reference", gray_suite)
    ]
    
    benchmark_results = {}
    
    for suite_name, col_list in suites:
        print(f"\nEvaluating Suite: [{suite_name}] (Total {len(col_list)} Colors)...")
        print("-" * 145)
        print(f"{'Model Architecture':<25} | {'RMSE':<8} | {'MAE':<8} | {'MaxErr':<8} | {'P95Err':<8} | {'PeakErr':<9} | {'FluxErr':<9} | {'Delta RMSE vs Full':<25}")
        print("-" * 145)
        
        suite_metrics_by_model = {}
        
        # 预计算教师网络集成基准输出 (Teacher Ensemble Reference)
        gts = []
        L_arr = []
        S_arr = []
        C_arr = []
        
        for _, c_single in col_list:
            c_b = np.tile(c_single, (n_pts, 1))
            l_val = float(0.299 * c_single[0] + 0.587 * c_single[1] + 0.114 * c_single[2])
            s_val = float(np.max(c_single) - np.min(c_single))
            c_val = float(c_single[0]*c_single[1] + c_single[1]*c_single[2] + c_single[2]*c_single[0])
            
            with torch.no_grad():
                c_t = torch.from_numpy(c_b).to(device).float()
                dx_t = torch.from_numpy(grid_dx).unsqueeze(-1).to(device).float()
                dy_t = torch.from_numpy(grid_dy).unsqueeze(-1).to(device).float()
                gt_val = torch.stack([query_teacher_transmission(t, c_t, dx_t, dy_t).squeeze(-1) for t in teachers.values()], dim=0).mean(dim=0).cpu().numpy()
            
            gts.append(gt_val)
            L_arr.append(np.full(n_pts, l_val, dtype=np.float32))
            S_arr.append(np.full(n_pts, s_val, dtype=np.float32))
            C_arr.append(np.full(n_pts, c_val, dtype=np.float32))
            
        full_rmse = 0.0
        
        for m_name in ["Full", "Without_S", "Without_Csym", "Luma_Only"]:
            m_info = models[m_name]
            p_curr = m_info["params"]
            fn_curr = m_info["fn"]
            
            diffs = []
            abs_diffs = []
            pk_errs = []
            fl_errs = []
            
            for i in range(len(col_list)):
                pred = fn_curr(p_curr, L_arr[i], S_arr[i], C_arr[i], grid_dx, grid_dy)
                gt = gts[i]
                diff = pred - gt
                diffs.append(diff)
                abs_diffs.append(np.abs(diff))
                
                pk = abs(pred[center_idx] - gt[center_idx]) / max(gt[center_idx], 1e-6)
                fl = abs(np.sum(pred)*dA - np.sum(gt)*dA) / max(np.sum(gt)*dA, 1e-6)
                pk_errs.append(pk)
                fl_errs.append(fl)
                
            all_diff = np.concatenate(diffs)
            all_abs = np.concatenate(abs_diffs)
            
            rmse = float(np.sqrt(np.mean(all_diff**2)))
            mae = float(np.mean(all_abs))
            max_e = float(np.max(all_abs))
            p95_e = float(np.percentile(all_abs, 95))
            pk_e = float(np.mean(pk_errs) * 100.0)
            fl_e = float(np.mean(fl_errs) * 100.0)
            
            if m_name == "Full":
                full_rmse = rmse
                delta_rmse_str = "0.00000 (Baseline)"
                delta_val = 0.0
            else:
                delta_val = rmse - full_rmse
                pct_change = (delta_val / max(full_rmse, 1e-6)) * 100.0
                delta_rmse_str = f"+{delta_val:.5f} ({pct_change:+.1f}%)"
                
            suite_metrics_by_model[m_name] = {
                "rmse": rmse, "mae": mae, "max_err": max_e, "p95_err": p95_e,
                "peak_err_pct": pk_e, "flux_err_pct": fl_e,
                "delta_rmse_vs_full": delta_val
            }
            
            print(f"{m_name:<25} | {rmse:<8.5f} | {mae:<8.5f} | {max_e:<8.5f} | {p95_e:<8.5f} | {pk_e:<8.2f}% | {fl_e:<8.2f}% | {delta_rmse_str:<25}")
            
        benchmark_results[suite_name] = suite_metrics_by_model
        print("-" * 145)
        
    return benchmark_results

def display_ablation_summary(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print("\n" + "=" * 130)
    print("CHROMATIC DECOUPLING & ORTHOGONAL SLICE ABLATION BENCHMARK (S & C_sym)")
    print("=" * 130)
    print(f"Timestamp: {data.get('timestamp')}")
    print(f"Artifact : {json_path}")
    print("=" * 130)
    bench = data.get("ablation_benchmark", {})
    for suite_name, suite_models in bench.items():
        print(f"\n[Test Suite] {suite_name}")
        hdr = f"{'Model Variant':<25} | {'RMSE':<8} | {'MAE':<8} | {'Max Err':<8} | {'P95 Err':<8} | {'Peak Err%':<10} | {'Flux Err%':<10} | {'ΔRMSE vs Full'}"
        print(hdr)
        print("-" * len(hdr))
        full_rmse = suite_models.get("Full", {}).get("rmse", 1.0)
        for m_name, m_metrics in suite_models.items():
            rmse = m_metrics['rmse']
            mae = m_metrics['mae']
            max_e = m_metrics['max_err']
            p95_e = m_metrics['p95_err']
            pk_e = m_metrics['peak_err_pct']
            fl_e = m_metrics['flux_err_pct']
            if m_name == "Full":
                delta_str = "0.00000 (Baseline)"
            else:
                delta = rmse - full_rmse
                pct = (delta / max(full_rmse, 1e-6)) * 100.0
                delta_str = f"+{delta:.5f} ({pct:+.1f}%)"
            print(f"{m_name:<25} | {rmse:<8.5f} | {mae:<8.5f} | {max_e:<8.5f} | {p95_e:<8.5f} | {pk_e:<9.2f}% | {fl_e:<9.2f}% | {delta_str}")
    print("=" * 130)

# 4. 主程序入口

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Orthogonal chromatic ablation study for S and C_sym")
    parser.add_argument("--recompute", action="store_true", help="Re-fit 40,000 points and re-run all sweeps")
    args = parser.parse_args()

    if not args.recompute and os.path.exists(OUTPUT_ABLATION_JSON):
        print(f"[Ablation Study] Found precomputed ablation results at {OUTPUT_ABLATION_JSON}.")
        display_ablation_summary(OUTPUT_ABLATION_JSON)
        sys.exit(0)

    teachers = load_all_teacher_models(device=DEVICE)
    if not teachers:
        print("[Error] No teacher models found.")
        sys.exit(1)
        
    data = collect_dense_psf_dataset(teachers, n_samples=40000, seed=42, device=DEVICE)
    models = fit_ablation_models(data)
    
    benchmark_results = run_ablation_benchmark(models, teachers, device=DEVICE)
    
    # 序列化参数与消融结果
    serializable_models = {}
    for k, v in models.items():
        serializable_models[k] = [float(x) for x in v["params"]]
        
    output_manifest = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model_parameters": serializable_models,
        "ablation_benchmark": benchmark_results
    }
    
    with open(OUTPUT_ABLATION_JSON, "w", encoding="utf-8") as f:
        json.dump(output_manifest, f, indent=4)
        
    print(f"\n[Persistence] Ablation benchmark results saved to: {OUTPUT_ABLATION_JSON}")
    display_ablation_summary(OUTPUT_ABLATION_JSON)

