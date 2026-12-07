"""
Module: render.py
Description: Physical optical field simulation and neural point spread function (PSF) offline rendering engine for cathode ray tube (CRT) display emulation.

Theoretical Optical Pipeline:
1. Cathode EOTF Radiometric Linearization
2. Deflection Yoke Radial Misconvergence Modeling
3. Anisotropic Dual-Beam Continuous Spatial Integration
4. YIQ Composite Video Bandwidth Bandlimiting Filter
5. P22 Phosphor Efficiency Droop and Non-linear Decay Kinetics
6. Rigid Slotted Aperture Mask with Subpixel Optical Crosstalk
7. Critical-Angle Internal Reflection Halation Scattering Integral
8. Automatic Beam Limiter (ABL) Power Regulation and C^1 Continuous Colorimetric Tonemapping
"""

import os
import sys
import time
import math
import argparse
import numpy as np
import torch
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "renders")
DEFAULT_CHECKPOINT = os.path.join(BASE_DIR, "checkpoints", "best_psf_model.pth")
os.makedirs(DEFAULT_OUTPUT_DIR, exist_ok=True)


class CRTDynamicPSFNet(torch.nn.Module):
    """
    Deep Neural Dynamic Point Spread Function Network under strict Color Collinearity and Spatial Manifold Invariance.
    """
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(6, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, 3),
            torch.nn.Sigmoid()
        )
        self.base_sigma_x = torch.nn.Parameter(torch.tensor(0.36, dtype=torch.float32))
        self.base_sigma_y = torch.nn.Parameter(torch.tensor(0.32, dtype=torch.float32))
        self.base_sigma = torch.nn.Parameter(torch.tensor(0.45, dtype=torch.float32))

    def evaluate_psf(self, c_rgb, dx, dy):
        """
        Forward evaluation of dynamic point spread function radiance and anisotropic spatial distribution.
        
        Args:
            c_rgb: [..., 3] Input linear excitation radiance tensor.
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
        # Scalar radiance manifold projection ensuring collinearity between output and input color vectors
        dynamic_mod = torch.mean(dynamic_mod_3ch, dim=-1, keepdim=True)
        
        transmission = base_beam * (0.35 + 0.65 * dynamic_mod)
        return c_exp * transmission


def load_trained_crt_model(checkpoint_path=None, device=DEVICE):
    """
    Loads trained checkpoint weights for CRTDynamicPSFNet model.
    """
    if checkpoint_path is None:
        ckpt_candidate = os.path.join(BASE_DIR, "checkpoints", "best_psf_model.pth")
        if os.path.exists(ckpt_candidate):
            checkpoint_path = ckpt_candidate
            
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        return None
        
    try:
        state = torch.load(checkpoint_path, map_location=device)
        model = CRTDynamicPSFNet().to(device)
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"])
            if "base_sigma_x" in state and isinstance(state["base_sigma_x"], (float, int)):
                model.base_sigma_x.data = torch.tensor(float(state["base_sigma_x"]), device=device)
            if "base_sigma_y" in state and isinstance(state["base_sigma_y"], (float, int)):
                model.base_sigma_y.data = torch.tensor(float(state["base_sigma_y"]), device=device)
            if "base_sigma" in state and isinstance(state["base_sigma"], (float, int)):
                model.base_sigma.data = torch.tensor(float(state["base_sigma"]), device=device)
        elif isinstance(state, dict):
            model.load_state_dict(state)
        model.eval()
        print(f"[CRTDynamicPSFNet] Loaded trained model weights from: {checkpoint_path}")
        return model
    except Exception as e:
        print(f"[CRTDynamicPSFNet] Failed to load checkpoint: {e}")
        return None


@torch.no_grad()
def render_neural_physical_crt(
    model,
    image_rgb,
    prev_image_rgb=None,
    scale=8,
    sigma_y=0.55,            # Luminance channel video bandwidth low-pass filter half-width
    sigma_c=0.82,            # Chrominance subcarrier low-pass filter half-width
    chroma_delay=0.02,       # Chrominance subcarrier phase group delay
    convergence=0.18,        # Deflection yoke radial dynamic misconvergence intensity
    phosphor_sat=0.15,       # P22 green phosphor efficiency droop saturation factor
    ribbon_density=1.00,     # Horizontal phosphor triad structural spatial frequency
    spot_bloom=0.45,         # Electron beam space-charge thermal blooming expansion factor
    phosphor_grain=0.03,     # Microscopic phosphor crystallite specular refractive grain
    gap_ratio=0.30,          # Vertical inter-scanline extinction gap duty cycle
    scanline_depth=0.85,     # Scanline extinction contrast modulation depth
    rgb_strength=0.65,       # Physical phosphor triad chromaticity separation factor
    subpixel_crosstalk=0.035,# Subpixel optical cross-leakage operator coefficient
    phosphor_decay=1.00,     # P22 phosphor temporal afterglow decay intensity
    phosphor_g_trail=1.25,   # Green phosphor slow-decay persistent tail enhancement
    incandescence=0.40,      # High-radiance incandescent core transition factor
    bloom=0.04,              # Near-field optical bulb halo scattering coefficient
    halation=0.02,           # Leaded glass critical-angle internal reflection halation
    abl_strength=0.30,       # Automatic Beam Limiter (ABL) power supply regulation strength
    apl_knee=0.20,           # Average Picture Level (APL) activation knee threshold
    exposure=1.40,           # Radiant flux exposure baseline scaling factor
    brightness=1.00,         # Linear physical display luminance bias factor
    backlight_match=0.00,    # Uniform backlight transmission alignment factor
    gamma=2.20,              # Cathode transfer characteristic exponent (Gamma)
    saturation=1.00,         # Phosphor chromaticity saturation fidelity multiplier
    mask_type="rgb",         # Phosphor mask spatial pattern ("rgb", "none")
    device=DEVICE,
    **kwargs
):
    """
    Master Laboratory-Grade Physical Optical Field Simulation Pipeline.
    """
    H, W, _ = image_rgb.shape
    if model is not None:
        model.eval()
    
    img_f = image_rgb.astype(np.float32) / 255.0
    img_linear = np.power(img_f, gamma)
    out_h = H * scale
    out_w = W * scale
    
    img_t = torch.from_numpy(img_linear).to(device)
    
    # 0. P22 mineral phosphor bimolecular decay kinetics
    if prev_image_rgb is not None and phosphor_decay > 0.0:
        prev_f = prev_image_rgb.astype(np.float32) / 255.0
        prev_linear = np.power(prev_f, gamma)
        prev_t = torch.from_numpy(prev_linear).to(device)
        
        alpha_r = 0.095 * phosphor_decay
        alpha_g = 0.225 * phosphor_decay * phosphor_g_trail
        alpha_b = 0.025 * phosphor_decay
        
        decay_r = (prev_t[..., 0] * alpha_r) / torch.pow(torch.clamp(1.0 + 0.20 * prev_t[..., 0], min=1e-4), 0.85)
        decay_g = (prev_t[..., 1] * alpha_g) / torch.pow(torch.clamp(1.0 + 0.40 * prev_t[..., 1], min=1e-4), 0.85)
        decay_b = (prev_t[..., 2] * alpha_b) / torch.pow(torch.clamp(1.0 + 0.05 * prev_t[..., 2], min=1e-4), 0.85)
        
        non_linear_afterglow = torch.stack([decay_r, decay_g, decay_b], dim=-1)
        img_t = torch.clamp(img_t + non_linear_afterglow, 0.0, 1.0)
    
    # 1. Automatic Beam Limiter (ABL) macro power regulation
    luma_frame = 0.299 * img_t[..., 0] + 0.587 * img_t[..., 1] + 0.114 * img_t[..., 2]
    global_apl = float(torch.mean(luma_frame).item())
    global_abl_gain = 1.0 if global_apl <= apl_knee else 1.0 / (1.0 + abl_strength * ((global_apl - apl_knee) / max(1.0 - apl_knee, 1e-4)))
    
    # 2. Deflection yoke radial dynamic misconvergence coordinate displacement
    y_coords = torch.arange(out_h, device=device).float() / scale
    x_coords = torch.arange(out_w, device=device).float() / scale
    
    y_center = torch.floor(y_coords).long()
    sub_y = (y_coords - y_center.float() - 0.5)
    
    y0_idx = torch.clamp(y_center, 0, H - 1)
    y1_idx = torch.clamp(torch.where(sub_y >= 0, y_center + 1, y_center - 1), 0, H - 1)
    
    x_idx = torch.clamp(torch.floor(x_coords).long(), 0, W - 1)
    sub_x = (x_coords - x_idx.float() - 0.5)
    
    grid_y0 = y0_idx.unsqueeze(1).expand(out_h, out_w)
    grid_y1 = y1_idx.unsqueeze(1).expand(out_h, out_w)
    grid_x_idx = x_idx.unsqueeze(0).expand(out_h, out_w)
    grid_sub_y = sub_y.unsqueeze(1).expand(out_h, out_w)
    grid_sub_x = sub_x.unsqueeze(0).expand(out_h, out_w)
    
    norm_u = (grid_x_idx.float() / max(float(W - 1), 1.0)) - 0.5
    norm_v = (grid_y0.float() / max(float(H - 1), 1.0)) - 0.5
    r2 = norm_u**2 + norm_v**2
    shift_r_x = norm_u * r2 * (convergence * 0.01 * float(W))
    shift_b_x = -norm_u * r2 * (convergence * 0.01 * float(W))
    
    # 3. YIQ analog bandwidth bandlimiting filter
    def filter_scanline(grid_y):
        y_accum = torch.zeros((out_h, out_w), device=device)
        y_weight = torch.zeros((out_h, out_w), device=device)
        i_accum = torch.zeros((out_h, out_w), device=device)
        q_accum = torch.zeros((out_h, out_w), device=device)
        c_weight = torch.zeros((out_h, out_w), device=device)
        
        for dx in range(-2, 3):
            nx_r = torch.clamp(torch.floor(grid_x_idx.float() + dx + shift_r_x).long(), 0, W - 1)
            nx_g = torch.clamp(grid_x_idx + dx, 0, W - 1)
            nx_b = torch.clamp(torch.floor(grid_x_idx.float() + dx + shift_b_x).long(), 0, W - 1)
            
            sample_r = img_t[grid_y, nx_r, 0]
            sample_g = img_t[grid_y, nx_g, 1]
            sample_b = img_t[grid_y, nx_b, 2]
            
            sample_y = 0.2990 * sample_r + 0.5870 * sample_g + 0.1140 * sample_b
            sample_i = 0.5959 * sample_r - 0.2746 * sample_g - 0.3213 * sample_b
            sample_q = 0.2115 * sample_r - 0.5227 * sample_g + 0.3112 * sample_b
            
            dx_val = grid_sub_x - float(dx)
            kw_y = torch.exp(-0.5 * (dx_val / max(sigma_y, 1e-4))**2)
            kw_c = torch.exp(-0.5 * ((dx_val + chroma_delay) / max(sigma_c, 1e-4))**2)
            
            y_accum += sample_y * kw_y
            y_weight += kw_y
            i_accum += sample_i * kw_c
            q_accum += sample_q * kw_c
            c_weight += kw_c
            
        filt_y = y_accum / torch.clamp(y_weight, min=1e-5)
        filt_i = i_accum / torch.clamp(c_weight, min=1e-5)
        filt_q = q_accum / torch.clamp(c_weight, min=1e-5)
        
        line_r = filt_y + 0.9560502 * filt_i + 0.6207550 * filt_q
        line_g = filt_y - 0.2720523 * filt_i - 0.6472057 * filt_q
        line_b = filt_y - 1.1067044 * filt_i + 1.7044213 * filt_q
        return torch.clamp(torch.stack([line_r, line_g, line_b], dim=-1), min=0.0)

    c_line0 = filter_scanline(grid_y0)
    c_line1 = filter_scanline(grid_y1)
    
    # 4. Phosphor saturation and non-linear quantum efficiency droop
    def apply_phosphor_sat(c_line):
        sat_g = phosphor_sat * torch.clamp(c_line[..., 1] - 0.70, min=0.0)**1.5
        sat_b = (phosphor_sat * 0.45) * torch.clamp(c_line[..., 2] - 0.70, min=0.0)**1.5
        sat_r = (phosphor_sat * 0.15) * torch.clamp(c_line[..., 0] - 0.70, min=0.0)**1.5
        return torch.stack([
            c_line[..., 0] / (1.0 + sat_r),
            c_line[..., 1] / (1.0 + sat_g),
            c_line[..., 2] / (1.0 + sat_b)
        ], dim=-1)

    c_sat0 = apply_phosphor_sat(c_line0)
    c_sat1 = apply_phosphor_sat(c_line1)
    
    dist_y0 = grid_sub_y.unsqueeze(-1)
    dist_y1 = (torch.where(grid_sub_y >= 0, grid_sub_y - 1.0, grid_sub_y + 1.0)).unsqueeze(-1)
    
    if model is not None:
        # 5. Live Deep Neural Dynamic PSF Forward Pass
        dx0 = torch.zeros_like(dist_y0)
        beam0 = model.evaluate_psf(c_sat0, dx0, dist_y0)
        beam1 = model.evaluate_psf(c_sat1, dx0, dist_y1)
        direct_raster = beam0 + beam1
    else:
        # 5. Super-Gaussian Dual-Beam Spatial Integration
        def calc_supergaussian_beam(dist_y, c_sat):
            beam_energy = torch.max(c_sat, dim=-1, keepdim=True)[0]
            dyn_sigma = torch.clamp(0.24 + 0.18 * torch.pow(beam_energy, 1.2) * spot_bloom, min=0.20, max=0.52)
            u = dist_y / dyn_sigma
            beam_prof = torch.exp(-0.5 * torch.pow(u * u, 1.18))
            eff_scanline_depth = scanline_depth * (1.0 - 0.20 * backlight_match)
            profile = (1.0 - eff_scanline_depth) + eff_scanline_depth * beam_prof
            
            white_hot_thresh = torch.clamp((beam_energy - 0.75) / 0.25, 0.0, 1.0) ** 2.0
            incand_color = torch.lerp(c_sat, beam_energy.expand_as(c_sat), white_hot_thresh * 0.30 * incandescence)
            return incand_color * profile

        direct_raster = calc_supergaussian_beam(dist_y0, c_sat0) + calc_supergaussian_beam(dist_y1, c_sat1)
    
    # 6. Physical Slotted Aperture Mask and Optical Crosstalk
    if mask_type in ["rgb", "trinitron", "slot"]:
        px_x = torch.arange(out_w, device=device).float()
        triad_phase = (px_x * ribbon_density / (scale / 3.0)) % 3.0
        
        dist_r = torch.abs(triad_phase - 0.5)
        dist_g = torch.abs(triad_phase - 1.5)
        dist_b = torch.abs(triad_phase - 2.5)
        
        step_r = torch.clamp((0.45 - dist_r) / 0.10, 0.0, 1.0)
        step_g = torch.clamp((0.45 - dist_g) / 0.10, 0.0, 1.0)
        step_b = torch.clamp((0.45 - dist_b) / 0.10, 0.0, 1.0)
        
        phi_r = 0.5 * (1.0 - torch.cos(step_r * np.pi))
        phi_g = 0.5 * (1.0 - torch.cos(step_g * np.pi))
        phi_b = 0.5 * (1.0 - torch.cos(step_b * np.pi))
        
        s = rgb_strength * (1.0 - 0.25 * backlight_match)
        mask_r = (1.0 - s) + (1.0 + 2.0 * s) * phi_r * 0.6666
        mask_g = (1.0 - s) + (1.0 + 2.0 * s) * phi_g * 0.6666
        mask_b = (1.0 - s) + (1.0 + 2.0 * s) * phi_b * 0.6666
        base_mask = torch.stack([mask_r, mask_g, mask_b], dim=-1).unsqueeze(0).expand(out_h, -1, -1)
        
        if subpixel_crosstalk > 0.0:
            k = subpixel_crosstalk
            cross_r = base_mask[..., 0] * (1.0 - 2.0 * k) + (base_mask[..., 1] + base_mask[..., 2]) * k
            cross_g = base_mask[..., 1] * (1.0 - 2.0 * k) + (base_mask[..., 0] + base_mask[..., 2]) * k
            cross_b = base_mask[..., 2] * (1.0 - 2.0 * k) + (base_mask[..., 0] + base_mask[..., 1]) * k
            phosphor_mask = torch.stack([cross_r, cross_g, cross_b], dim=-1)
        else:
            phosphor_mask = base_mask
        
        if phosphor_grain > 0.0:
            py_grid = torch.arange(out_h, device=device).float().unsqueeze(1)
            px_grid = torch.arange(out_w, device=device).float().unsqueeze(0)
            hash1 = torch.sin(px_grid * 12.9898 + py_grid * 78.233) * 43758.5453
            hash1 = (hash1 - torch.floor(hash1)) - 0.5
            hash2 = torch.sin(px_grid * 93.9898 + py_grid * 67.345) * 24634.6345
            hash2 = (hash2 - torch.floor(hash2)) - 0.5
            grain = (0.6 * hash1 + 0.4 * hash2).unsqueeze(-1)
            
            b_energy = torch.max(direct_raster, dim=-1, keepdim=True)[0]
            sparkle = 1.0 + phosphor_grain * grain * torch.sqrt(torch.clamp(b_energy, min=0.01))
            phosphor_mask = phosphor_mask * sparkle
        
        b_em = torch.max(direct_raster, dim=-1, keepdim=True)[0]
        bloom_flood = torch.clamp((b_em - 0.65) / 0.35, 0.0, 1.0) ** 1.6 * 0.75
        final_rgb_mask = torch.lerp(phosphor_mask, torch.ones_like(phosphor_mask) * 1.0, bloom_flood)
    else:
        final_rgb_mask = torch.ones((out_h, out_w, 3), device=device)
        
    raster_out = direct_raster * final_rgb_mask
    
    # 7. Selective Optical PSF Field Integration
    glow_gate = torch.clamp((img_t - 0.65) / 0.35, min=0.0, max=1.0)
    glow_emitter = img_t * (glow_gate * glow_gate)
    
    glow_accum = torch.zeros((out_h, out_w, 3), device=device)
    total_kernel_weight = 7.8286
    r_extent = 2
    
    for dy in range(-r_extent, r_extent + 1):
        ny_idx = torch.clamp(grid_y0 + dy, 0, H - 1)
        dist_y = grid_sub_y - float(dy)
        for dx in range(-r_extent, r_extent + 1):
            nx_idx = torch.clamp(grid_x_idx + dx, 0, W - 1)
            dist_x = grid_sub_x - float(dx)
            r = torch.sqrt(dist_x**2 + dist_y**2 + 1e-6)
            phi = 0.60 * torch.exp(-0.5 * (r / 1.00)**2) + 0.40 / pow(1.0 + (r / 1.50)**2.0, 1.00)
            glow_accum += glow_emitter[ny_idx, nx_idx] * phi.unsqueeze(-1)
            
    pure_glow = glow_accum / total_kernel_weight
    
    # 8. Radiant flux scaling and C^1 continuous soft-knee colorimetric tonemapping
    lum_scale = exposure * brightness * (1.0 + 0.15 * backlight_match)
    total_emission = (raster_out * 1.50 + pure_glow * (bloom * 1.0 + halation * 0.6)) * global_abl_gain * lum_scale
    total_emission = torch.cat([total_emission[..., :2], total_emission[..., 2:3] * 1.12], dim=-1)
    
    max_em = torch.max(total_emission, dim=-1, keepdim=True)[0]
    knee = 0.75
    comp_max = torch.where(max_em <= knee, max_em, 1.0 - (1.0 - knee) * torch.exp(-(max_em - knee) / (1.0 - knee)))
    comp_emission = torch.where(max_em > 1e-4, total_emission * (comp_max / torch.clamp(max_em, min=1e-4)), total_emission)
    
    final_rgb = torch.pow(torch.clamp(comp_emission, 0.0, 1.0), 1.0 / gamma)
    
    if saturation != 1.0:
        luma = 0.299 * final_rgb[..., 0:1] + 0.587 * final_rgb[..., 1:2] + 0.114 * final_rgb[..., 2:3]
        final_rgb = torch.clamp(torch.lerp(luma, final_rgb, saturation), 0.0, 1.0)
        
    return (final_rgb.cpu().numpy() * 255.0).astype(np.uint8)


def generate_retro_demo_scene(width=128, height=112):
    """
    Synthesizes calibration target with primary color swatches and linear radiometric gray wedge.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:30, :] = [20, 24, 82]
    canvas[30:70, :] = [100, 100, 100]
    canvas[70:, :] = [24, 68, 36]
    canvas[10:20, 15:45] = [255, 255, 255]
    canvas[40:55, 10:25] = [230, 40, 40]
    canvas[40:55, 30:45] = [40, 210, 40]
    canvas[40:55, 50:65] = [40, 90, 240]
    canvas[40:55, 70:85] = [240, 220, 40]
    for i in range(width):
        val = int(255 * (i / width))
        canvas[80:90, i] = [val, val, val]
    return canvas


def main():
    parser = argparse.ArgumentParser(description="CRT-Imitate Physical Optical Field Simulation Engine")
    parser.add_argument("--image", type=str, default="demo", help="Input image filepath or scene preset")
    parser.add_argument("--prev_image", type=str, default="", help="Previous temporal frame filepath for phosphor decay kinetics")
    parser.add_argument("--scale", type=int, default=8, help="Supersampling magnification scale (default: 8)")
    parser.add_argument("--sigma_y", type=float, default=0.28, help="Luminance channel bandwidth half-width (default: 0.28)")
    parser.add_argument("--sigma_c", type=float, default=0.48, help="Chrominance low-pass filter half-width (default: 0.48)")
    parser.add_argument("--chroma_delay", type=float, default=0.00, help="Chrominance subcarrier phase delay (default: 0.00)")
    parser.add_argument("--convergence", type=float, default=0.10, help="Deflection yoke dynamic misconvergence intensity (default: 0.10)")
    parser.add_argument("--phosphor_sat", type=float, default=0.15, help="P22 phosphor efficiency droop factor (default: 0.15)")
    parser.add_argument("--ribbon_density", type=float, default=1.00, help="Phosphor triad spatial frequency multiplier (default: 1.00)")
    parser.add_argument("--spot_bloom", type=float, default=0.35, help="Electron beam space-charge blooming expansion (default: 0.35)")
    parser.add_argument("--phosphor_grain", type=float, default=0.01, help="Phosphor crystallite refractive sparkle grain (default: 0.01)")
    parser.add_argument("--gap_ratio", type=float, default=0.30, help="Inter-scanline extinction gap ratio (default: 0.30)")
    parser.add_argument("--scanline_depth", type=float, default=0.85, help="Scanline modulation contrast depth (default: 0.85)")
    parser.add_argument("--rgb_strength", type=float, default=0.45, help="Phosphor triad chromaticity contrast (default: 0.45)")
    parser.add_argument("--phosphor_decay", type=float, default=1.00, help="P22 phosphor temporal decay coefficient (default: 1.00)")
    parser.add_argument("--phosphor_g_trail", type=float, default=1.25, help="Green phosphor persistent tail factor (default: 1.25)")
    parser.add_argument("--incandescence", type=float, default=0.50, help="Specular incandescence transition factor (default: 0.50)")
    parser.add_argument("--bloom", type=float, default=0.06, help="Near-field bulb scattering halo coefficient (default: 0.06)")
    parser.add_argument("--halation", type=float, default=0.04, help="Leaded glass critical-angle halation coefficient (default: 0.04)")
    parser.add_argument("--abl_strength", type=float, default=0.30, help="Automatic Beam Limiter (ABL) regulation intensity (default: 0.30)")
    parser.add_argument("--apl_knee", type=float, default=0.20, help="Average Picture Level (APL) activation threshold (default: 0.20)")
    parser.add_argument("--exposure", type=float, default=1.15, help="Radiant flux exposure scaling (default: 1.15)")
    parser.add_argument("--brightness", type=float, default=1.00, help="Physical display luminance multiplier (default: 1.00)")
    parser.add_argument("--backlight_match", type=float, default=0.00, help="Backlight uniformity matching factor (default: 0.00)")
    parser.add_argument("--gamma", type=float, default=2.20, help="Cathode EOTF response exponent (default: 2.20)")
    parser.add_argument("--saturation", type=float, default=1.00, help="Colorimetric saturation multiplier (default: 1.00)")
    parser.add_argument("--mask", type=str, default="rgb", choices=["rgb", "none"], help="Phosphor micro-pattern structure type")
    parser.add_argument("--output", type=str, default="", help="Output image destination filepath")
    args = parser.parse_args()

    model = load_trained_crt_model(DEFAULT_CHECKPOINT, device=DEVICE)
    if model is None:
        print("[INFO] No neural checkpoint loaded. Running analytical laboratory physical pipeline.")
    
    target_path = args.image
    if not os.path.exists(target_path):
        if os.path.exists(target_path + ".png"):
            target_path = target_path + ".png"
        elif os.path.exists(target_path + ".jpg"):
            target_path = target_path + ".jpg"

    if os.path.exists(target_path) and os.path.isfile(target_path):
        raw_pil = Image.open(target_path).convert("RGB")
        input_rgb = np.array(raw_pil)
        base_name = os.path.splitext(os.path.basename(target_path))[0]
    else:
        input_rgb = generate_retro_demo_scene(width=128, height=112)
        base_name = "demo"

    prev_rgb = None
    if args.prev_image and os.path.exists(args.prev_image):
        prev_rgb = np.array(Image.open(args.prev_image).convert("RGB"))

    final_rendered = render_neural_physical_crt(
        model=model,
        image_rgb=input_rgb,
        prev_image_rgb=prev_rgb,
        scale=args.scale,
        sigma_y=args.sigma_y,
        sigma_c=args.sigma_c,
        chroma_delay=args.chroma_delay,
        convergence=args.convergence,
        phosphor_sat=args.phosphor_sat,
        ribbon_density=args.ribbon_density,
        spot_bloom=args.spot_bloom,
        phosphor_grain=args.phosphor_grain,
        gap_ratio=args.gap_ratio,
        scanline_depth=args.scanline_depth,
        rgb_strength=args.rgb_strength,
        phosphor_decay=args.phosphor_decay,
        phosphor_g_trail=args.phosphor_g_trail,
        mask_type=args.mask,
        incandescence=args.incandescence,
        bloom=args.bloom,
        halation=args.halation,
        abl_strength=args.abl_strength,
        apl_knee=args.apl_knee,
        exposure=args.exposure,
        brightness=args.brightness,
        backlight_match=args.backlight_match,
        gamma=args.gamma,
        saturation=args.saturation,
        device=DEVICE
    )
    
    save_path = args.output if args.output else os.path.join(DEFAULT_OUTPUT_DIR, f"{base_name}_neural_crt_{args.scale}x.png")
    Image.fromarray(final_rendered).save(save_path)
    print(f"[EXPORT] Rendering complete: {save_path}")


if __name__ == "__main__":
    main()
