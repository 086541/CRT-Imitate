"""
verify_convergence_and_multiseed.py - Rigorous Single-Variable TRF & 5-Seed Audit

Compares three strictly controlled optimization tracks under identical double-precision
(float64) Trust Region Reflective (`scipy.optimize.least_squares(..., method="trf")`),
identical box constraints, and identical 5-seed neutral-baseline random initializations
([42, 101, 555, 777, 2026]):

1. Track A (`raw_patch_trf`): Teacher-free direct TRF on raw microscopic 32x32 captures.
2. Track B (`teacher_patch_trf`): Identical 32x32 hexagonal patch TRF using the exact
   same training inputs x_sub, but regressing against 6-Teacher Ensemble predictions.
3. Track C (`teacher_manifold_trf`): Direct float64 TRF on per-seed 40,000 phase-space
   samples from the 6-Teacher Ensemble (without Ridge warm-start, matching fit_empirical
   bounds and 2.0x center weighting).

Every track is evaluated on:
- TRF KKT optimality, function/Jacobian evaluations, and box-boundary saturation hits.
- Full disjoint dataset splits: Train (52,430) / Val (6,553) / Test (6,553) sensor errors
  (RMSE, MAE, PSNR, and predicted radiance mean).
- Distillation fidelity to the 6-Teacher Ensemble (independent 20,000-pt held-out manifold
  and full 6,553 test patches).
- Physical single-pixel PSF spot diagnostics (peak, (-2, 0) edge leakage, total flux).
- End-to-end two-pass shader macro-scene rendering across I1-I8 (960x720 PSNR, SSIM, dE00).
"""

import os
os.environ.setdefault("SHIM_MCCOMPAT", "0x800000001")

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import moderngl
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fit_empirical import collect_dense_psf_dataset  # noqa: E402
from student import load_all_teacher_models  # noqa: E402
import reproduction.scripts.evaluate_independent_testset as eit  # noqa: E402
import reproduction.scripts.generate_independent_stimuli as gis  # noqa: E402

DATASET_PATH = ROOT / "dataset" / "crt_dataset_32x32.npz"
SPLIT_PATH = ROOT / "checkpoints" / "split_indices.npz"
PAPER_PARAMS_PATH = ROOT / "checkpoints" / "hierarchical_empirical_params.json"
PASS0_SLANG_PATH = ROOT / "shaders" / "crt-hierarchical-downsample-pass0.slang"
PASS1_SLANG_PATH = ROOT / "shaders" / "crt-hierarchical-downsample-pass1.slang"
OUT_VERIFY_JSON = ROOT / "checkpoints" / "teacher_free_multiseed_audit.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PARAM_NAMES = [
    "sx0", "kx", "sy0", "ky",
    "a0", "a1", "a2", "a3", "a4", "a5",
    "al_x", "al_y", "al_s",
]

HEX_CENTERS = np.array([
    [0.0, 0.0],   # P0
    [2.0, 0.0],   # P1
    [1.0, 2.0],   # P2
    [-1.0, 2.0],  # P3
    [-2.0, 0.0],  # P4
    [-1.0, -2.0], # P5
    [1.0, -2.0],  # P6
], dtype=np.float64)

BOUNDS_LOWER = np.array(
    [0.20, -0.10, 0.30, 0.05, -2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
    dtype=np.float64,
)
BOUNDS_UPPER = np.array(
    [0.60, 0.30, 0.70, 0.50, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0],
    dtype=np.float64,
)
BOUNDS_SPAN = BOUNDS_UPPER - BOUNDS_LOWER

# Unbiased physical baseline: generic Gaussian beam priors and zeroed higher-order
# chromatic/residual coefficients (eliminates post-hoc initialization leakage).
NEUTRAL_INIT = np.array(
    [0.35, 0.10, 0.45, 0.15, -0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    dtype=np.float64,
)


class DifferentiableHierarchicalPSF(nn.Module):
    """Differentiable 7-point hexagonal rasterizer for the 13-parameter analytical PSF."""

    def __init__(self, init_p):
        super().__init__()
        self.p = nn.Parameter(
            torch.from_numpy(np.array(init_p, dtype=np.float64)).double()
        )
        gy, gx = np.meshgrid(
            np.linspace(-2.0, 2.0, 32, dtype=np.float64),
            np.linspace(-2.0, 2.0, 32, dtype=np.float64),
            indexing="ij",
        )
        self.register_buffer("grid_x", torch.from_numpy(gx))
        self.register_buffer("grid_y", torch.from_numpy(gy))
        self.register_buffer("centers", torch.from_numpy(HEX_CENTERS))

    def forward(self, x_hex):
        B = x_hex.shape[0]
        p = self.p
        sx0, kx, sy0, ky = p[0], p[1], p[2], p[3]
        a0, a1, a2, a3, a4, a5 = p[4], p[5], p[6], p[7], p[8], p[9]
        al_x, al_y, al_s = p[10], p[11], p[12]

        out_img = torch.zeros(B, 32, 32, 3, device=x_hex.device, dtype=x_hex.dtype)

        for p_idx in range(7):
            c_p = x_hex[:, p_idx, :]
            c_r, c_g, c_b = c_p[:, 0:1], c_p[:, 1:2], c_p[:, 2:3]

            L = 0.299 * c_r + 0.587 * c_g + 0.114 * c_b
            S = (
                torch.max(c_p, dim=-1, keepdim=True).values
                - torch.min(c_p, dim=-1, keepdim=True).values
            )
            C_sym = c_r * c_g + c_g * c_b + c_b * c_r

            sig_x = torch.clamp(sx0 + kx * L, 0.20, 0.80).unsqueeze(-1)
            sig_y = torch.clamp(
                sy0 + ky * torch.pow(torch.clamp(L, min=0.0), 0.55), 0.20, 0.80
            ).unsqueeze(-1)

            dx = (self.grid_x - self.centers[p_idx, 0]).unsqueeze(0)
            dy = (self.grid_y - self.centers[p_idx, 1]).unsqueeze(0)

            r2_aniso = (dx / sig_x) ** 2 + (dy / sig_y) ** 2
            B_kernel = torch.exp(-0.5 * r2_aniso)

            q = a0 + a1 * L + a2 * (L ** 2) + a3 * S + a4 * (S ** 2) + a5 * C_sym
            M_color = torch.sigmoid(torch.clamp(q, -10.0, 10.0)).unsqueeze(-1)

            x2 = dx ** 2
            y2 = dy ** 2
            r2 = x2 + y2
            L_3d = L.unsqueeze(-1)
            S_3d = S.unsqueeze(-1)
            R = al_x * L_3d * x2 + al_y * L_3d * y2 + al_s * S_3d * r2
            mod = torch.clamp(1.0 + R, min=0.0)

            T_p = torch.clamp(B_kernel * M_color * mod, 0.0, 1.0)
            out_img = out_img + c_p.unsqueeze(1).unsqueeze(2) * T_p.unsqueeze(-1)

        return out_img


def load_paper_reference_params():
    """Load the paper's calibrated 13 Variant C coefficients for drift comparison."""
    manifest = json.loads(PAPER_PARAMS_PATH.read_text(encoding="utf-8"))
    sk = manifest["parameters"]["spatial_kernel"]
    cm = manifest["parameters"]["color_modulation"]
    rr = manifest["parameters"]["relative_residual"]
    return np.array([
        sk["sigma_x0"], sk["kx"], sk["sigma_y0"], sk["ky"],
        cm["a0_bias"], cm["a1_L"], cm["a2_L2"], cm["a3_S"], cm["a4_S2"], cm["a5_C_sym"],
        rr["alpha_x"], rr["alpha_y"], rr["alpha_s"],
    ], dtype=np.float64)


def audit_dataset_splits():
    """Verify strict train/val/test disjointness and return float64 normalized arrays."""
    print("=" * 80, flush=True)
    print("[Audit] Verifying Dataset Split Partition Integrity", flush=True)
    print("=" * 80, flush=True)
    raw = np.load(DATASET_PATH)
    splits = np.load(SPLIT_PATH)

    train_idx = splits["train_indices"]
    val_idx = splits["val_indices"]
    test_idx = splits["test_indices"]

    s_train, s_val, s_test = set(train_idx), set(val_idx), set(test_idx)
    overlap_tv = len(s_train & s_val)
    overlap_tt = len(s_train & s_test)
    overlap_vt = len(s_val & s_test)
    total_samples = len(raw["x"])

    print(f"  * Total Dataset Size : {total_samples}", flush=True)
    print(f"  * Train / Val / Test : {len(train_idx)} / {len(val_idx)} / {len(test_idx)}", flush=True)
    print(f"  * Pairwise Overlaps  : {overlap_tv}, {overlap_tt}, {overlap_vt} (Must be 0)", flush=True)
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0, "FATAL: Data leak detected!"
    print("  -> PASSED: Zero data leakage between train, val, and test splits.\n", flush=True)

    x = raw["x"].astype(np.float64) / 255.0 if raw["x"].dtype == np.uint8 else raw["x"].astype(np.float64)
    y = raw["y"].astype(np.float64) / 255.0 if raw["y"].dtype == np.uint8 else raw["y"].astype(np.float64)
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx], x[test_idx], y[test_idx]


def rasterize_teacher_patches(teachers, x_arr, batch_size=256):
    """Evaluate 6-Teacher Ensemble rasterized 32x32 patches for a given input array."""
    gy, gx = np.meshgrid(
        np.linspace(-2.0, 2.0, 32, dtype=np.float32),
        np.linspace(-2.0, 2.0, 32, dtype=np.float32),
        indexing="ij",
    )
    grid_base = torch.from_numpy(np.stack([gx, gy], axis=-1))
    preds = []
    with torch.no_grad():
        for start in range(0, len(x_arr), batch_size):
            xb = torch.from_numpy(x_arr[start : start + batch_size].astype(np.float32)).to(DEVICE)
            gb = grid_base.unsqueeze(0).expand(len(xb), -1, -1, -1).to(DEVICE)
            ens_out = torch.stack([t(xb, gb) for t in teachers.values()], dim=0).mean(dim=0)
            preds.append(ens_out.cpu().numpy().astype(np.float64))
    return np.concatenate(preds, axis=0)


def compute_patch_metrics(model, x_arr, y_arr, batch_size=1024):
    """Evaluate RMSE, MAE, MSE, PSNR, and radiance means over a patch split."""
    model.eval()
    ds = TensorDataset(torch.from_numpy(x_arr), torch.from_numpy(y_arr))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    sq_sum, abs_sum, pred_sum, target_sum, count = 0.0, 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            pred = model(bx)
            diff = pred - by
            sq_sum += float(torch.sum(diff ** 2).item())
            abs_sum += float(torch.sum(torch.abs(diff)).item())
            pred_sum += float(torch.sum(pred).item())
            target_sum += float(torch.sum(by).item())
            count += diff.numel()
    mse = sq_sum / count
    rmse = float(np.sqrt(mse))
    mae = abs_sum / count
    psnr = float(-10.0 * np.log10(max(mse, 1e-12)))
    return {
        "rmse": rmse,
        "mae": mae,
        "mse": mse,
        "psnr": psnr,
        "pred_mean": pred_sum / count,
        "target_mean": target_sum / count,
    }


class MacroSceneEvaluator:
    """In-memory two-pass Slang-to-GLSL ModernGL evaluator across I1-I8 stimuli."""

    _PSF_FN_PATTERN = re.compile(
        r"float evaluate_hierarchical_empirical_psf\("
        r"vec3 c_rgb, float dx, float dy, float edge_x2, float edge_y2\)\s*\{.*?\n\}",
        flags=re.DOTALL,
    )

    def __init__(self):
        self.ctx = moderngl.create_context(standalone=True)
        self.renderer = self.ctx.info.get("GL_RENDERER", "")
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype="f4")
        self.vbo = self.ctx.buffer(quad)
        self.pass0_base = PASS0_SLANG_PATH.read_text(encoding="utf-8")
        if len(self._PSF_FN_PATTERN.findall(self.pass0_base)) != 1:
            raise RuntimeError(f"Expected unique PSF function block in {PASS0_SLANG_PATH}")

        pass1_src = PASS1_SLANG_PATH.read_text(encoding="utf-8")
        self.pass1_prog = self.ctx.program(
            vertex_shader=eit.QUAD_VERT,
            fragment_shader=eit.slang_to_glsl_pass1(pass1_src),
        )
        self.pass1_vao = self.ctx.vertex_array(self.pass1_prog, [(self.vbo, "2f", "in_pos")])

        gens = [
            ("I1_Grayscale_Stairs", gis.make_i1_grayscale_stairs),
            ("I2_Saturation_Gamut", gis.make_i2_saturation_gamut),
            ("I3_Nyquist_Grid", gis.make_i3_nyquist_grid),
            ("I4_Impulse_Points", gis.make_i4_impulse_points),
            ("I5_Low_Luminance_Ramp", gis.make_i5_low_luminance_ramp),
            ("I6_Full_Color_Ramps", gis.make_i6_full_color_ramps),
            ("I7_Diagonal_Crosshatch", gis.make_i7_diagonal_crosshatch),
            ("I8_Synthetic_Text_UI", gis.make_i8_synthetic_text_ui),
        ]

        self.scenes = []
        for s_name, gen_fn in gens:
            in_rgb = gen_fn()
            in_bgr = cv2.cvtColor(in_rgb, cv2.COLOR_RGB2BGR)
            in_rgba = cv2.cvtColor(in_bgr, cv2.COLOR_BGR2RGBA)
            h_s, w_s = in_bgr.shape[:2]
            raw_ref = eit.generate_crt_reference(in_bgr)
            ref_blurred = cv2.GaussianBlur(raw_ref, (7, 7), 1.2)
            in_tex = self.ctx.texture((w_s, h_s), 4, in_rgba[::-1, :, :].copy().tobytes())
            self.scenes.append({
                "name": s_name,
                "w": w_s,
                "h": h_s,
                "in_tex": in_tex,
                "raw_ref": raw_ref,
                "ref_blurred": ref_blurred,
            })

        w_0, h_0 = self.scenes[0]["w"], self.scenes[0]["h"]
        self.p0_tex = self.ctx.texture((w_0 * 2, h_0 * 4), 4, dtype="f2")
        self.p0_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbo_p0 = self.ctx.framebuffer(color_attachments=[self.p0_tex])
        self.eval_tex = self.ctx.texture((960, 720), 4, dtype="f1")
        self.fbo_eval = self.ctx.framebuffer(color_attachments=[self.eval_tex])

    def _compile_pass0(self, p_vec):
        sx0, kx, sy0, ky, a0, a1, a2, a3, a4, a5, al_x, al_y, al_s = p_vec
        fn_code = f"""float evaluate_hierarchical_empirical_psf(vec3 c_rgb, float dx, float dy, float edge_x2, float edge_y2)
{{
    float L = 0.299 * c_rgb.r + 0.587 * c_rgb.g + 0.114 * c_rgb.b;
    float S = max(max(c_rgb.r, c_rgb.g), c_rgb.b) - min(min(c_rgb.r, c_rgb.g), c_rgb.b);
    float C_sym = c_rgb.r * c_rgb.g + c_rgb.g * c_rgb.b + c_rgb.b * c_rgb.r;
    float sig_x = clamp(({sx0:.8f} + {kx:.8f} * L) * (1.0 + params.EDGE_FOCUS_X * edge_x2), 0.20, 0.80);
    float sig_y = clamp(({sy0:.8f} + {ky:.8f} * pow(max(L, 0.0), 0.55)) * (1.0 + params.EDGE_FOCUS_Y * edge_y2), 0.20, 0.80);
    float r2_aniso = (dx * dx) / (sig_x * sig_x) + (dy * dy) / (sig_y * sig_y);
    float B = exp(-0.5 * r2_aniso);
    float q = ({a0:.8f}) + ({a1:.8f}) * L + ({a2:.8f}) * (L * L)
            + ({a3:.8f}) * S + ({a4:.8f}) * (S * S) + ({a5:.8f}) * C_sym;
    float M = 1.0 / (1.0 + exp(-clamp(q, -10.0, 10.0)));
    float x2 = dx * dx;
    float y2 = dy * dy;
    float r2 = x2 + y2;
    float R = ({al_x:.8f}) * L * x2 + ({al_y:.8f}) * L * y2 + ({al_s:.8f}) * S * r2;
    float mod = max(0.0, 1.0 + R);
    return clamp(B * M * mod, 0.0, 1.0);
}}"""
        src = self._PSF_FN_PATTERN.sub(fn_code, self.pass0_base, count=1)
        prog = self.ctx.program(
            vertex_shader=eit.QUAD_VERT,
            fragment_shader=eit.slang_to_glsl_pass0(src),
        )
        vao = self.ctx.vertex_array(prog, [(self.vbo, "2f", "in_pos")])
        return prog, vao

    def evaluate(self, p_vec):
        """Render I1-I8 through the two-pass shader pipeline for a candidate parameter vector."""
        prog0, vao0 = self._compile_pass0(p_vec)
        psnrs_7x7, psnrs_raw, ssims_7x7, de00s_7x7 = [], [], [], []
        i3_h_ctr = 0.0
        try:
            for sc in self.scenes:
                w_s, h_s = sc["w"], sc["h"]
                eit.setup_uniforms_pass0(prog0, w_s, h_s)
                eit.setup_uniforms_pass1(self.pass1_prog, w_s, h_s, 960, 720)

                self.fbo_p0.use()
                sc["in_tex"].use(0)
                vao0.render(moderngl.TRIANGLE_STRIP)

                self.fbo_eval.use()
                self.p0_tex.use(0)
                self.pass1_vao.render(moderngl.TRIANGLE_STRIP)
                self.ctx.finish()

                raw = self.fbo_eval.read(components=4)
                img_arr = np.frombuffer(raw, dtype=np.uint8).reshape((720, 960, 4))
                out_bgr = cv2.cvtColor(img_arr[::-1, :, :3], cv2.COLOR_RGB2BGR)
                reduced = cv2.GaussianBlur(out_bgr, (7, 7), 1.2)

                psnrs_7x7.append(eit.calc_psnr(reduced, sc["ref_blurred"]))
                psnrs_raw.append(eit.calc_psnr(out_bgr, sc["raw_ref"]))
                ssims_7x7.append(eit.calc_ssim(reduced, sc["ref_blurred"]))
                de00s_7x7.append(eit.csu.calc_image_ciede2000(reduced, sc["ref_blurred"]))

                if sc["name"] == "I3_Nyquist_Grid":
                    out_rgb_norm = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
                    h_slice = out_rgb_norm[60:300, 240, 1]
                    h_peak, h_valley = float(np.max(h_slice)), float(np.min(h_slice))
                    i3_h_ctr = float((h_peak - h_valley) / max(h_peak + h_valley, 1e-4))
        finally:
            vao0.release()
            prog0.release()

        return {
            "psnr_7x7_mean": float(np.mean(psnrs_7x7)),
            "psnr_raw_mean": float(np.mean(psnrs_raw)),
            "ssim_7x7_mean": float(np.mean(ssims_7x7)),
            "delta_e00_7x7_mean": float(np.mean(de00s_7x7)),
            "i3_h_ctr": float(i3_h_ctr),
        }

    def close(self):
        for sc in self.scenes:
            sc["in_tex"].release()
        self.fbo_eval.release()
        self.eval_tex.release()
        self.fbo_p0.release()
        self.p0_tex.release()
        self.pass1_vao.release()
        self.pass1_prog.release()
        self.vbo.release()
        self.ctx.release()


def evaluate_psf_manifold(p_vec, data):
    """Evaluate analytical 13-parameter PSF on dense phase-space samples."""
    sx0, kx, sy0, ky, a0, a1, a2, a3, a4, a5, al_x, al_y, al_s = p_vec
    L, S, C_sym, dx, dy = data["L"], data["S"], data["C_sym"], data["dx"], data["dy"]
    sig_x = np.clip(sx0 + kx * L, 0.20, 0.80)
    sig_y = np.clip(sy0 + ky * np.power(np.maximum(L, 0.0), 0.55), 0.20, 0.80)
    B = np.exp(-0.5 * ((dx / sig_x) ** 2 + (dy / sig_y) ** 2))
    q = a0 + a1 * L + a2 * (L ** 2) + a3 * S + a4 * (S ** 2) + a5 * C_sym
    M = 1.0 / (1.0 + np.exp(-np.clip(q, -10.0, 10.0)))
    x2, y2 = dx ** 2, dy ** 2
    R = al_x * L * x2 + al_y * L * y2 + al_s * S * (x2 + y2)
    return np.clip(B * M * np.maximum(0.0, 1.0 + R), 0.0, 1.0)


def evaluate_spot_integrity(p_vec):
    """Measure physical center peak, (-2, 0) edge tail leakage, and total energy flux."""
    model = DifferentiableHierarchicalPSF(p_vec).to(DEVICE)
    x_single = torch.zeros(1, 7, 3, dtype=torch.float64, device=DEVICE)
    x_single[0, 0, :] = 1.0
    with torch.no_grad():
        spot = model(x_single)[0, :, :, 0].cpu().numpy()
    center_val = float(spot[15:17, 15:17].mean())
    edge_val = float(spot[15, 0])
    corner_val = float(spot[0:2, 0:2].mean())
    total_flux = float(spot.sum())
    return {
        "center_peak_val": center_val,
        "edge_dx_minus2_val": edge_val,
        "corner_val": corner_val,
        "total_flux_sum": total_flux,
        "edge_to_center_ratio": edge_val / max(center_val, 1e-12),
    }


def detect_bounds_hits(p_vec, tol=1e-3):
    """Identify parameters pinned against lower or upper box constraints."""
    hits = []
    for name, val, lo, hi in zip(PARAM_NAMES, p_vec, BOUNDS_LOWER, BOUNDS_UPPER):
        if abs(val - lo) <= tol:
            hits.append(f"{name}=LOW({lo:.2f})")
        elif abs(val - hi) <= tol:
            hits.append(f"{name}=HIGH({hi:.2f})")
    return hits


def fit_patch_trf(x_sub, y_sub, init_p, max_nfev=150):
    """Fit 13 PSF parameters to 32x32 patches via exact float64 TRF."""
    x_t = torch.from_numpy(x_sub).to(DEVICE)
    y_t = torch.from_numpy(y_sub).to(DEVICE)
    model = DifferentiableHierarchicalPSF(init_p).to(DEVICE)

    def residual_fn(p_vec):
        with torch.no_grad():
            model.p.copy_(torch.from_numpy(p_vec).to(DEVICE))
            return (model(x_t) - y_t).flatten().cpu().numpy()

    t0 = time.time()
    res = least_squares(
        residual_fn,
        x0=init_p,
        bounds=(BOUNDS_LOWER, BOUNDS_UPPER),
        method="trf",
        max_nfev=max_nfev,
    )
    return res, time.time() - t0


def fit_manifold_trf(manifold_data, init_p, max_nfev=150):
    """Fit 13 PSF parameters directly to Teacher scalar manifold via float64 TRF."""
    target = manifold_data["T"].astype(np.float64)
    mask_c = (np.abs(manifold_data["dx"]) < 0.02) & (np.abs(manifold_data["dy"]) < 0.02)

    def residual_fn(p_vec):
        diff = evaluate_psf_manifold(p_vec, manifold_data) - target
        diff[mask_c] *= 2.0
        return diff

    t0 = time.time()
    res = least_squares(
        residual_fn,
        x0=init_p,
        bounds=(BOUNDS_LOWER, BOUNDS_UPPER),
        method="trf",
        max_nfev=max_nfev,
    )
    return res, time.time() - t0


def evaluate_parameter_vector(
    p_opt, paper_p,
    x_train, y_train, x_val, y_val, x_test, y_test,
    x_test_sub, y_teacher_test_sub, heldout_manifold,
    macro_evaluator,
):
    """Compute patch, manifold, spot, and macro-scene metrics for a parameter vector."""
    model = DifferentiableHierarchicalPSF(p_opt).to(DEVICE)

    m_train = compute_patch_metrics(model, x_train, y_train)
    m_val = compute_patch_metrics(model, x_val, y_val)
    m_test = compute_patch_metrics(model, x_test, y_test)
    m_patch_distill = compute_patch_metrics(model, x_test_sub, y_teacher_test_sub)

    mani_diff = evaluate_psf_manifold(p_opt, heldout_manifold) - heldout_manifold["T"].astype(np.float64)
    mani_mse = float(np.mean(mani_diff ** 2))
    m_mani_distill = {
        "rmse": float(np.sqrt(mani_mse)),
        "mae": float(np.mean(np.abs(mani_diff))),
        "psnr": float(-10.0 * np.log10(max(mani_mse, 1e-12))),
    }

    bounds_hits = detect_bounds_hits(p_opt)
    spot = evaluate_spot_integrity(p_opt)
    param_drift = float(np.linalg.norm(p_opt - paper_p))
    macro_metrics = macro_evaluator.evaluate(p_opt)

    return {
        "bounds_hits": bounds_hits,
        "param_drift": param_drift,
        "sensor_train": m_train,
        "sensor_val": m_val,
        "sensor_test": m_test,
        "teacher_patch_distill_test": m_patch_distill,
        "teacher_manifold_distill": m_mani_distill,
        "spot_integrity": spot,
        "macro_scenes_i1_i8": macro_metrics,
    }


def evaluate_seed_outcome(
    label, res, elapsed_s, init_p, paper_p,
    x_train, y_train, x_val, y_val, x_test, y_test,
    x_test_sub, y_teacher_test_sub, heldout_manifold,
    macro_evaluator,
):
    """Compile convergence, sensor alignment, distillation fidelity, and physical integrity."""
    p_opt = res.x.astype(np.float64)
    ev = evaluate_parameter_vector(
        p_opt, paper_p,
        x_train, y_train, x_val, y_val, x_test, y_test,
        x_test_sub, y_teacher_test_sub, heldout_manifold,
        macro_evaluator,
    )

    m_test = ev["sensor_test"]
    m_mani_distill = ev["teacher_manifold_distill"]
    m_patch_distill = ev["teacher_patch_distill_test"]
    spot = ev["spot_integrity"]
    macro = ev["macro_scenes_i1_i8"]
    bounds_hits = ev["bounds_hits"]

    print(
        f"  [{label:<20}] {elapsed_s:5.1f}s | nfev={res.nfev:3d} njev={res.njev:2d} "
        f"| Opt={res.optimality:.2e} | Bounds={len(bounds_hits)} "
        f"| TestPSNR={m_test['psnr']:.2f}dB MAE={m_test['mae']:.5f} Mean={m_test['pred_mean']:.4f} "
        f"| ManiDistill={m_mani_distill['psnr']:.2f}dB PatchDistill={m_patch_distill['psnr']:.2f}dB "
        f"| EdgeLeak={spot['edge_dx_minus2_val']:.4f} Flux={spot['total_flux_sum']:.1f} "
        f"| I1-I8={macro['psnr_7x7_mean']:.2f}dB dE={macro['delta_e00_7x7_mean']:.3f}",
        flush=True,
    )

    return {
        "init_p": init_p.tolist(),
        "final_p": p_opt.tolist(),
        "trf_status": int(res.status),
        "trf_message": str(res.message),
        "trf_nfev": int(res.nfev),
        "trf_njev": int(res.njev),
        "trf_cost": float(res.cost),
        "trf_optimality": float(res.optimality),
        "elapsed_s": float(elapsed_s),
        "bounds_hit_count": len(bounds_hits),
        "bounds_hits": bounds_hits,
        "param_l2_drift_vs_variant_c": ev["param_drift"],
        "sensor_train": ev["sensor_train"],
        "sensor_val": ev["sensor_val"],
        "sensor_test": m_test,
        "teacher_patch_distill_test": m_patch_distill,
        "teacher_manifold_distill": m_mani_distill,
        "spot_integrity": spot,
        "macro_scenes_i1_i8": macro,
    }


def summarize_track(runs):
    """Aggregate 5-seed statistics for a single optimization track."""
    p_mat = np.array([r["final_p"] for r in runs], dtype=np.float64)
    opts = [r["trf_optimality"] for r in runs]
    hits = [r["bounds_hit_count"] for r in runs]
    test_psnrs = [r["sensor_test"]["psnr"] for r in runs]
    test_maes = [r["sensor_test"]["mae"] for r in runs]
    test_rmses = [r["sensor_test"]["rmse"] for r in runs]
    test_pred_means = [r["sensor_test"]["pred_mean"] for r in runs]
    mani_psnrs = [r["teacher_manifold_distill"]["psnr"] for r in runs]
    patch_psnrs = [r["teacher_patch_distill_test"]["psnr"] for r in runs]
    patch_maes = [r["teacher_patch_distill_test"]["mae"] for r in runs]
    edges = [r["spot_integrity"]["edge_dx_minus2_val"] for r in runs]
    fluxes = [r["spot_integrity"]["total_flux_sum"] for r in runs]
    drifts = [r["param_l2_drift_vs_variant_c"] for r in runs]
    macro_psnr_7x7 = [r["macro_scenes_i1_i8"]["psnr_7x7_mean"] for r in runs]
    macro_psnr_raw = [r["macro_scenes_i1_i8"]["psnr_raw_mean"] for r in runs]
    macro_ssim_7x7 = [r["macro_scenes_i1_i8"]["ssim_7x7_mean"] for r in runs]
    macro_de00_7x7 = [r["macro_scenes_i1_i8"]["delta_e00_7x7_mean"] for r in runs]
    macro_i3_ctr = [r["macro_scenes_i1_i8"]["i3_h_ctr"] for r in runs]

    return {
        "n_seeds": len(runs),
        "optimality_mean": float(np.mean(opts)),
        "optimality_max": float(np.max(opts)),
        "bounds_hit_mean": float(np.mean(hits)),
        "bounds_hit_min_max": [int(np.min(hits)), int(np.max(hits))],
        "sensor_test_psnr_mean": float(np.mean(test_psnrs)),
        "sensor_test_psnr_std": float(np.std(test_psnrs)),
        "sensor_test_mae_mean": float(np.mean(test_maes)),
        "sensor_test_mae_std": float(np.std(test_maes)),
        "sensor_test_rmse_mean": float(np.mean(test_rmses)),
        "sensor_test_rmse_std": float(np.std(test_rmses)),
        "sensor_test_pred_mean_mean": float(np.mean(test_pred_means)),
        "sensor_test_pred_mean_std": float(np.std(test_pred_means)),
        "sensor_test_target_mean": float(runs[0]["sensor_test"]["target_mean"]),
        "teacher_manifold_distill_psnr_mean": float(np.mean(mani_psnrs)),
        "teacher_manifold_distill_psnr_std": float(np.std(mani_psnrs)),
        "teacher_patch_distill_psnr_mean": float(np.mean(patch_psnrs)),
        "teacher_patch_distill_psnr_std": float(np.std(patch_psnrs)),
        "teacher_patch_distill_mae_mean": float(np.mean(patch_maes)),
        "teacher_patch_distill_mae_std": float(np.std(patch_maes)),
        "spot_edge_leak_mean": float(np.mean(edges)),
        "spot_edge_leak_std": float(np.std(edges)),
        "spot_flux_sum_mean": float(np.mean(fluxes)),
        "spot_flux_sum_std": float(np.std(fluxes)),
        "param_l2_drift_mean": float(np.mean(drifts)),
        "param_l2_drift_std": float(np.std(drifts)),
        "macro_scenes_i1_i8": {
            "psnr_7x7_mean": float(np.mean(macro_psnr_7x7)),
            "psnr_7x7_std": float(np.std(macro_psnr_7x7)),
            "psnr_raw_mean": float(np.mean(macro_psnr_raw)),
            "psnr_raw_std": float(np.std(macro_psnr_raw)),
            "ssim_7x7_mean": float(np.mean(macro_ssim_7x7)),
            "ssim_7x7_std": float(np.std(macro_ssim_7x7)),
            "delta_e00_7x7_mean": float(np.mean(macro_de00_7x7)),
            "delta_e00_7x7_std": float(np.std(macro_de00_7x7)),
            "i3_h_ctr_mean": float(np.mean(macro_i3_ctr)),
            "i3_h_ctr_std": float(np.std(macro_i3_ctr)),
        },
        "param_mean": np.mean(p_mat, axis=0).tolist(),
        "param_std": np.std(p_mat, axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trf-patches", type=int, default=768, help="Patches per seed for Track A & Track B TRF")
    parser.add_argument("--n-test-distill", type=int, default=6553, help="Held-out test patches for Teacher patch distillation eval (default: full 6,553 test split)")
    parser.add_argument("--n-manifold", type=int, default=40000, help="Per-seed training phase-space samples from Teacher Ensemble")
    parser.add_argument("--n-manifold-test", type=int, default=20000, help="Independent held-out phase-space samples for manifold evaluation")
    parser.add_argument("--max-nfev", type=int, default=150, help="Max function evaluations per TRF run")
    args = parser.parse_args()

    print("=" * 96, flush=True)
    print("SINGLE-VARIABLE FLOAT64 TRF CONVERGENCE & 5-SEED ABLATION AUDIT", flush=True)
    print(f"Protocol: float64 | method='trf' | max_nfev={args.max_nfev} | patches={args.n_trf_patches} | neutral_init ±10% span", flush=True)
    print("=" * 96, flush=True)

    x_train, y_train, x_val, y_val, x_test, y_test = audit_dataset_splits()
    paper_p = load_paper_reference_params()

    teachers = load_all_teacher_models(device=DEVICE)
    if not teachers:
        raise RuntimeError("Teacher ensemble checkpoints not found under checkpoints/ensemble.")

    print(f"\n[Precompute] Extracting independent held-out manifold ({args.n_manifold_test} pts, seed=9999)...", flush=True)
    heldout_manifold = collect_dense_psf_dataset(teachers, n_samples=args.n_manifold_test, seed=9999, device=DEVICE)

    if args.n_test_distill >= len(x_test):
        x_test_sub = x_test
    else:
        test_rng = np.random.RandomState(2026)
        test_sub_idx = test_rng.choice(len(x_test), size=args.n_test_distill, replace=False)
        x_test_sub = x_test[test_sub_idx]

    print(f"\n[Precompute] Generating Teacher Ensemble targets for {len(x_test_sub)} held-out test patches...", flush=True)
    y_teacher_test_sub = rasterize_teacher_patches(teachers, x_test_sub)

    macro_evaluator = MacroSceneEvaluator()
    try:
        print(f"[Macro Evaluator] Initialized ModernGL ({macro_evaluator.renderer}) on I1-I8 (960x720).", flush=True)
        paper_ref_eval = evaluate_parameter_vector(
            paper_p, paper_p,
            x_train, y_train, x_val, y_val, x_test, y_test,
            x_test_sub, y_teacher_test_sub, heldout_manifold,
            macro_evaluator,
        )
        paper_spot = paper_ref_eval["spot_integrity"]
        paper_macro = paper_ref_eval["macro_scenes_i1_i8"]
        print(
            f"[Paper Variant C Ref] TestPSNR={paper_ref_eval['sensor_test']['psnr']:.3f}dB "
            f"MAE={paper_ref_eval['sensor_test']['mae']:.5f} Mean={paper_ref_eval['sensor_test']['pred_mean']:.4f} "
            f"| ManiDistill={paper_ref_eval['teacher_manifold_distill']['psnr']:.3f}dB "
            f"| PatchDistill={paper_ref_eval['teacher_patch_distill_test']['psnr']:.3f}dB "
            f"| Spot edge={paper_spot['edge_dx_minus2_val']:.5f} flux={paper_spot['total_flux_sum']:.2f} "
            f"| I1-I8 7x7={paper_macro['psnr_7x7_mean']:.3f}dB dE={paper_macro['delta_e00_7x7_mean']:.3f}\n",
            flush=True,
        )

        seeds = [42, 101, 555, 777, 2026]
        tracks = {
            "raw_patch_trf": [],
            "teacher_patch_trf": [],
            "teacher_manifold_trf": [],
        }

        for seed in seeds:
            print(f"\n>>> Seed {seed} (Neutral Init ±10% span & seed-specific targets) <<<", flush=True)
            rng = np.random.RandomState(seed)
            init_p = np.clip(
                NEUTRAL_INIT + rng.uniform(-0.10, 0.10, size=13) * BOUNDS_SPAN,
                BOUNDS_LOWER + 1e-3,
                BOUNDS_UPPER - 1e-3,
            )
            sub_idx = rng.choice(len(x_train), size=args.n_trf_patches, replace=False)
            x_sub = x_train[sub_idx]
            y_raw_sub = y_train[sub_idx]
            y_teacher_sub = rasterize_teacher_patches(teachers, x_sub)

            res_raw, t_raw = fit_patch_trf(x_sub, y_raw_sub, init_p, max_nfev=args.max_nfev)
            tracks["raw_patch_trf"].append(
                evaluate_seed_outcome(
                    "raw_patch_trf", res_raw, t_raw, init_p, paper_p,
                    x_train, y_train, x_val, y_val, x_test, y_test,
                    x_test_sub, y_teacher_test_sub, heldout_manifold,
                    macro_evaluator,
                )
            )

            res_tpatch, t_tpatch = fit_patch_trf(x_sub, y_teacher_sub, init_p, max_nfev=args.max_nfev)
            tracks["teacher_patch_trf"].append(
                evaluate_seed_outcome(
                    "teacher_patch_trf", res_tpatch, t_tpatch, init_p, paper_p,
                    x_train, y_train, x_val, y_val, x_test, y_test,
                    x_test_sub, y_teacher_test_sub, heldout_manifold,
                    macro_evaluator,
                )
            )

            train_manifold = collect_dense_psf_dataset(
                teachers, n_samples=args.n_manifold, seed=seed, device=DEVICE
            )
            res_tmani, t_tmani = fit_manifold_trf(train_manifold, init_p, max_nfev=args.max_nfev)
            tracks["teacher_manifold_trf"].append(
                evaluate_seed_outcome(
                    "teacher_manifold_trf", res_tmani, t_tmani, init_p, paper_p,
                    x_train, y_train, x_val, y_val, x_test, y_test,
                    x_test_sub, y_teacher_test_sub, heldout_manifold,
                    macro_evaluator,
                )
            )
    finally:
        macro_evaluator.close()

    summaries = {name: summarize_track(runs) for name, runs in tracks.items()}

    print("\n" + "=" * 96, flush=True)
    print("5-SEED SINGLE-VARIABLE TRF SUMMARY", flush=True)
    print("=" * 96, flush=True)
    for name, s in summaries.items():
        ms = s["macro_scenes_i1_i8"]
        print(
            f"[{name}]\n"
            f"  Opt mean/max        : {s['optimality_mean']:.3e} / {s['optimality_max']:.3e}\n"
            f"  Bounds hit count    : mean {s['bounds_hit_mean']:.1f} (range {s['bounds_hit_min_max']})\n"
            f"  Test Sensor PSNR    : {s['sensor_test_psnr_mean']:.3f} ± {s['sensor_test_psnr_std']:.3f} dB "
            f"| MAE: {s['sensor_test_mae_mean']:.5f} ± {s['sensor_test_mae_std']:.5f} "
            f"| PredMean: {s['sensor_test_pred_mean_mean']:.4f} (Target: {s['sensor_test_target_mean']:.4f})\n"
            f"  HeldOut ManiDistill : {s['teacher_manifold_distill_psnr_mean']:.3f} ± {s['teacher_manifold_distill_psnr_std']:.3f} dB\n"
            f"  Full Patch Distill  : {s['teacher_patch_distill_psnr_mean']:.3f} ± {s['teacher_patch_distill_psnr_std']:.3f} dB "
            f"(MAE: {s['teacher_patch_distill_mae_mean']:.5f})\n"
            f"  Param L2 Drift      : {s['param_l2_drift_mean']:.4f} ± {s['param_l2_drift_std']:.4f}\n"
            f"  Edge Leak / Flux    : {s['spot_edge_leak_mean']:.5f} / {s['spot_flux_sum_mean']:.2f}\n"
            f"  Macro I1-I8 (7x7)   : PSNR={ms['psnr_7x7_mean']:.3f}±{ms['psnr_7x7_std']:.3f} dB, "
            f"SSIM={ms['ssim_7x7_mean']:.5f}±{ms['ssim_7x7_std']:.5f}, "
            f"dE00={ms['delta_e00_7x7_mean']:.3f}±{ms['delta_e00_7x7_std']:.3f}, "
            f"RawPSNR={ms['psnr_raw_mean']:.3f} dB, I3_CTR={ms['i3_h_ctr_mean']:.4f}",
            flush=True,
        )

    print("\nParameter Mean ± Std Across 5 Seeds (raw_patch_trf vs teacher_patch_trf vs teacher_manifold_trf):", flush=True)
    for idx, pname in enumerate(PARAM_NAMES):
        r_m, r_s = summaries["raw_patch_trf"]["param_mean"][idx], summaries["raw_patch_trf"]["param_std"][idx]
        p_m, p_s = summaries["teacher_patch_trf"]["param_mean"][idx], summaries["teacher_patch_trf"]["param_std"][idx]
        m_m, m_s = summaries["teacher_manifold_trf"]["param_mean"][idx], summaries["teacher_manifold_trf"]["param_std"][idx]
        print(
            f"  {pname:<6} | Ref={paper_p[idx]:>8.5f} | Raw={r_m:>8.5f}±{r_s:.4f} "
            f"| TPatch={p_m:>8.5f}±{p_s:.4f} | TManifold={m_m:>8.5f}±{m_s:.4f}",
            flush=True,
        )

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": {
            "optimizer": "scipy.optimize.least_squares(..., method='trf')",
            "precision": "float64",
            "init_scheme": "NEUTRAL_INIT + uniform(-0.10, 0.10) * (BOUNDS_UPPER - BOUNDS_LOWER)",
            "neutral_init": NEUTRAL_INIT.tolist(),
            "manifold_center_weight": 2.0,
            "manifold_per_seed_sampling": True,
            "max_nfev": args.max_nfev,
            "n_trf_patches_per_seed": args.n_trf_patches,
            "n_test_distill_patches": len(x_test_sub),
            "n_manifold_train_samples": args.n_manifold,
            "n_manifold_test_samples": args.n_manifold_test,
            "manifold_test_seed": 9999,
            "seeds": seeds,
            "param_names": PARAM_NAMES,
            "bounds_lower": BOUNDS_LOWER.tolist(),
            "bounds_upper": BOUNDS_UPPER.tolist(),
        },
        "paper_variant_c_reference": {
            "params": paper_p.tolist(),
            "sensor_test": paper_ref_eval["sensor_test"],
            "teacher_patch_distill_test": paper_ref_eval["teacher_patch_distill_test"],
            "teacher_manifold_distill": paper_ref_eval["teacher_manifold_distill"],
            "spot_integrity": paper_spot,
            "macro_scenes_i1_i8": paper_macro,
        },
        "summary": summaries,
        "seed_runs": tracks,
    }
    OUT_VERIFY_JSON.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    print(f"\n[Audit Record Saved] {OUT_VERIFY_JSON}", flush=True)


if __name__ == "__main__":
    main()
