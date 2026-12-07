#!/usr/bin/env python3
"""
CRT Procedural Reference Generator (Specification-informed Reference Model)
Usage:
    python generate_reference.py --input test_scene_240p.png \
                                 --config paper_documents/paper_springer/crt_reference_spec.json \
                                 --output reference_960x720.png
"""

import os
import sys
import json
import argparse
import hashlib
import cv2
import numpy as np

def load_spec(config_path):
    if not config_path or not os.path.exists(config_path):
        return None
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)

def generate_procedural_reference(im_240p, spec=None, return_stages=False):
    """
    Executes the 5-stage deterministic procedural CRT reference generation:
    Stage 1: Signal Linearization and Luma Proxy
    Stage 2: Gaussian Scanlines and Astigmatic Beam Blooming
    Stage 3: Trinitron Aperture Grille Mask Modulation
    Stage 4: Dual-Layer Optical Halation
    Stage 5: Phosphor Luminescence Saturation and Output Encoding
    """
    sim_w, sim_h = 960, 720
    interp_mode = cv2.INTER_LINEAR

    if spec and "resolution" in spec:
        res_info = spec["resolution"]
        out_res = res_info.get("output", [sim_w, sim_h])
        if isinstance(out_res, (list, tuple)) and len(out_res) == 2:
            sim_w, sim_h = int(out_res[0]), int(out_res[1])
        filter_str = res_info.get("input_filter", "INTER_LINEAR")
        interp_map = {
            "INTER_LINEAR": cv2.INTER_LINEAR,
            "INTER_NEAREST": cv2.INTER_NEAREST,
            "INTER_CUBIC": cv2.INTER_CUBIC,
            "INTER_LANCZOS4": cv2.INTER_LANCZOS4,
            "INTER_AREA": cv2.INTER_AREA,
        }
        interp_mode = interp_map.get(str(filter_str).upper(), cv2.INTER_LINEAR)

    gamma_in = 2.40
    w_r, w_g, w_b = 0.299, 0.587, 0.114
    sigma_base = 0.42
    k_bloom, p_bloom = 0.18, 0.82
    k_astig = 0.12
    scanline_floor = 0.15
    grille_period = 3.0
    centers = np.array([1.0 / 6.0, 0.5, 5.0 / 6.0])
    sigma_mask = 0.17
    mask_base = 0.75
    mask_depth = 0.70
    diffuse_size, diffuse_sigma, diffuse_weight = 13, 3.2, 0.050
    tir_size, tir_sigma, tir_weight = 21, 6.5, 0.028
    k_sat = 0.22
    gain = 1.22
    gamma_out = 1.0 / 2.40

    if spec and "stages" in spec:
        for st in spec["stages"]:
            p = st.get("parameters", {})
            sid = st.get("stage_id")
            if sid == 1:
                gamma_in = float(p.get("gamma_in", gamma_in))
                lw = p.get("luma_weights", {})
                w_r = float(lw.get("R", w_r))
                w_g = float(lw.get("G", w_g))
                w_b = float(lw.get("B", w_b))
            elif sid == 2:
                sigma_base = float(p.get("sigma_base", sigma_base))
                k_bloom = float(p.get("k_bloom", k_bloom))
                p_bloom = float(p.get("p_bloom", p_bloom))
                k_astig = float(p.get("k_astig", k_astig))
                scanline_floor = float(p.get("scanline_floor", scanline_floor))
            elif sid == 3:
                grille_period = float(p.get("grille_period", grille_period))
                centers = np.array(p.get("phase_centers", centers))
                sigma_mask = float(p.get("sigma_mask", sigma_mask))
                mask_base = float(p.get("base_transmittance", mask_base))
                mask_depth = float(p.get("modulation_depth", mask_depth))
            elif sid == 4:
                diffuse_size = int(p.get("diffuse_kernel_size", diffuse_size))
                diffuse_sigma = float(p.get("diffuse_sigma", diffuse_sigma))
                diffuse_weight = float(p.get("diffuse_weight", diffuse_weight))
                tir_size = int(p.get("tir_kernel_size", tir_size))
                tir_sigma = float(p.get("tir_sigma", tir_sigma))
                tir_weight = float(p.get("tir_weight", tir_weight))
            elif sid == 5:
                k_sat = float(p.get("k_sat", k_sat))
                gain = float(p.get("empirical_compensation_gain", p.get("energy_conservation_gain", gain)))
                gamma_out = float(p.get("gamma_out", gamma_out))

    # Stage 1: 3x Native Upscaling & Signal Linearization
    up = cv2.resize(im_240p, (sim_w, sim_h), interpolation=interp_mode)
    rgb_lin = np.power(up[:, :, ::-1].astype(np.float32) / 255.0, gamma_in)
    y_ch = w_r * rgb_lin[:, :, 0] + w_g * rgb_lin[:, :, 1] + w_b * rgb_lin[:, :, 2]

    # Stage 2: Gaussian Scanlines & Astigmatic Blooming
    y_coords_1d = np.arange(sim_h)
    x_coords_1d = np.arange(sim_w)
    y_grid_norm = ((y_coords_1d / max(sim_h - 1, 1) - 0.5) * 2.0)[:, None]
    r_y2 = y_grid_norm ** 2
    y_phase_arr = ((np.mod(y_coords_1d, 3.0) / 3.0 - 0.5) * 2.0)[:, None]

    spot_sigma = (sigma_base + k_bloom * np.power(y_ch, p_bloom)) * (1.0 + k_astig * r_y2)
    u = y_phase_arr / np.maximum(spot_sigma, 1e-4)
    scanline = np.exp(-0.5 * u * u) * (1.0 - scanline_floor) + scanline_floor

    # Stage 3: Aperture Grille Mask Modulation
    phase_1d = np.mod(x_coords_1d, grille_period) / grille_period
    weights_1d = np.zeros((sim_w, 3), dtype=np.float32)
    for c in range(3):
        d_phase = np.abs(phase_1d - centers[c])
        d_phase = np.minimum(d_phase, 1.0 - d_phase)
        weights_1d[:, c] = np.exp(-0.5 * (d_phase / sigma_mask) ** 2)
    weights_norm = weights_1d / np.maximum(weights_1d.sum(axis=1, keepdims=True), 1e-4)
    mask_2d = mask_base + mask_depth * weights_norm[None, :, :]

    beam = rgb_lin * scanline[:, :, None] * mask_2d

    # Stage 4: Optical Halation
    k_diff = cv2.getGaussianKernel(diffuse_size, diffuse_sigma)
    k_diff_2d = np.outer(k_diff, k_diff.T).astype(np.float32)
    k_diff_2d /= k_diff_2d.sum()

    k_tir = cv2.getGaussianKernel(tir_size, tir_sigma)
    k_tir_2d = np.outer(k_tir, k_tir.T).astype(np.float32)
    k_tir_2d /= k_tir_2d.sum()

    halo_diffuse = cv2.filter2D(beam, -1, k_diff_2d, borderType=cv2.BORDER_REFLECT) * diffuse_weight
    halo_ring = cv2.filter2D(beam, -1, k_tir_2d, borderType=cv2.BORDER_REFLECT) * tir_weight

    # Stage 5: Luminescence Saturation & Output Encoding
    total_light = beam + halo_diffuse + halo_ring
    comp = total_light / (1.0 + k_sat * total_light)
    out_rgb = np.clip(np.power(np.maximum(comp * gain, 0.0), gamma_out) * 255.0, 0, 255).astype(np.uint8)
    out_bgr = out_rgb[:, :, ::-1] # Return BGR for OpenCV cv2.imwrite

    if return_stages:
        stages = {
            "spec_params": {
                "gamma_in": gamma_in,
                "w_r": w_r, "w_g": w_g, "w_b": w_b,
                "sigma_base": sigma_base, "k_bloom": k_bloom, "p_bloom": p_bloom,
                "k_astig": k_astig, "scanline_floor": scanline_floor,
                "grille_period": grille_period, "centers": centers, "sigma_mask": sigma_mask,
                "mask_base": mask_base, "mask_depth": mask_depth,
                "diffuse_size": diffuse_size, "diffuse_sigma": diffuse_sigma, "diffuse_weight": diffuse_weight,
                "tir_size": tir_size, "tir_sigma": tir_sigma, "tir_weight": tir_weight,
                "k_sat": k_sat, "gain": gain, "gamma_out": gamma_out
            },
            "stage1": {
                "up": up,
                "rgb_lin": rgb_lin,
                "y_ch": y_ch
            },
            "stage2": {
                "spot_sigma": spot_sigma,
                "scanline": scanline
            },
            "stage3": {
                "weights_norm": weights_norm,
                "mask_2d": mask_2d,
                "beam": beam
            },
            "stage4": {
                "k_diff_sum": float(k_diff_2d.sum()),
                "k_tir_sum": float(k_tir_2d.sum()),
                "halo_diffuse": halo_diffuse,
                "halo_ring": halo_ring,
                "total_light": total_light
            },
            "stage5": {
                "comp": comp,
                "out_rgb": out_rgb
            }
        }
        return out_bgr, stages

    return out_bgr

def verify_procedural_stages(im_240p, spec, ref_bgr, stages):
    """
    Executes deep stage-by-stage invariant validation across all 5 procedural pipeline stages:
    - Stage 1: Linearization, luma weights normalization, color channel domain bounds [0, 1]
    - Stage 2: Spot sigma blooming bounds, scanline transmittance floor S(y) >= 0.15, S(y) <= 1.0
    - Stage 3: Trinitron 3-phase aperture grille mask partition of unity, M_c(x) in [0.75, 1.45]
    - Stage 4: Dual-layer halation Gaussian filter DC unity (sum=1.0), radiant flux non-negativity
    - Stage 5: Phosphor saturation compression, output gamma encoding, [0, 255] uint8 domain
    """
    p = stages["spec_params"]
    s1 = stages["stage1"]
    s2 = stages["stage2"]
    s3 = stages["stage3"]
    s4 = stages["stage4"]
    s5 = stages["stage5"]

    # Input validation
    assert im_240p is not None, "Input image must not be None"
    assert im_240p.ndim == 3 and im_240p.shape[2] == 3, f"Input must be 3-channel BGR, got shape {im_240p.shape}"
    assert im_240p.dtype == np.uint8, f"Input dtype must be uint8, got {im_240p.dtype}"

    # Stage 1: Linearization & Luma Proxy
    rgb_lin = s1["rgb_lin"]
    y_ch = s1["y_ch"]
    assert rgb_lin.shape[:2] == (ref_bgr.shape[0], ref_bgr.shape[1]), f"Stage 1 res mismatch: {rgb_lin.shape}"
    assert rgb_lin.min() >= 0.0 and rgb_lin.max() <= 1.0 + 1e-6, f"Linear RGB out of [0, 1]: [{rgb_lin.min()}, {rgb_lin.max()}]"
    assert y_ch.min() >= 0.0 and y_ch.max() <= 1.0 + 1e-6, f"Luma proxy Y out of [0, 1]: [{y_ch.min()}, {y_ch.max()}]"
    luma_sum = p["w_r"] + p["w_g"] + p["w_b"]
    assert abs(luma_sum - 1.0) < 1e-5, f"Luma weights must sum to 1.0, got {luma_sum}"
    print(f"  [Stage 1 Invariant] Output Res ({rgb_lin.shape[1]}x{rgb_lin.shape[0]}), Linear RGB [{rgb_lin.min():.3f}, {rgb_lin.max():.3f}], Luma Y [{y_ch.min():.3f}, {y_ch.max():.3f}], Luma weights sum={luma_sum:.4f} -> PASS")

    # Stage 2: Gaussian Scanlines & Astigmatic Blooming
    spot_sigma = s2["spot_sigma"]
    scanline = s2["scanline"]
    min_sigma = p["sigma_base"]
    max_sigma = (p["sigma_base"] + p["k_bloom"]) * (1.0 + p["k_astig"])
    assert spot_sigma.min() >= min_sigma - 1e-5, f"Spot sigma below base: {spot_sigma.min()} < {min_sigma}"
    assert spot_sigma.max() <= max_sigma + 1e-4, f"Spot sigma above max: {spot_sigma.max()} > {max_sigma}"
    assert scanline.min() >= p["scanline_floor"] - 1e-6, f"Scanline transmittance below floor: {scanline.min()} < {p['scanline_floor']}"
    assert scanline.max() <= 1.0 + 1e-6, f"Scanline transmittance above 1.0: {scanline.max()}"
    print(f"  [Stage 2 Invariant] Spot sigma in [{spot_sigma.min():.3f}, {spot_sigma.max():.3f}], Scanline S(y) in [{scanline.min():.3f}, {scanline.max():.3f}] (floor >= {p['scanline_floor']:.2f}) -> PASS")

    # Stage 3: Aperture Grille Mask Modulation
    weights_norm = s3["weights_norm"]
    mask_2d = s3["mask_2d"]
    beam = s3["beam"]
    w_sum = weights_norm.sum(axis=1)
    assert np.allclose(w_sum, 1.0, atol=1e-4), f"Mask weights partition of unity violated: min={w_sum.min()}, max={w_sum.max()}"
    assert mask_2d.min() >= p["mask_base"] - 1e-5, f"Mask below base transmittance: {mask_2d.min()} < {p['mask_base']}"
    assert mask_2d.max() <= (p["mask_base"] + p["mask_depth"]) + 1e-5, f"Mask above max depth: {mask_2d.max()} > {p['mask_base'] + p['mask_depth']}"
    assert beam.min() >= 0.0, f"Beam radiance negative: {beam.min()}"
    print(f"  [Stage 3 Invariant] Mask partition of unity sum=1.0000, Unnormalized mask M_c(x) in [{mask_2d.min():.3f}, {mask_2d.max():.3f}], Beam >= 0 -> PASS")

    # Stage 4: Optical Halation
    assert abs(s4["k_diff_sum"] - 1.0) < 1e-5, f"Diffuse halation kernel DC sum != 1.0: {s4['k_diff_sum']}"
    assert abs(s4["k_tir_sum"] - 1.0) < 1e-5, f"TIR halation kernel DC sum != 1.0: {s4['k_tir_sum']}"
    assert s4["halo_diffuse"].min() >= -1e-6, f"Diffuse halo negative: {s4['halo_diffuse'].min()}"
    assert s4["halo_ring"].min() >= -1e-6, f"TIR halo negative: {s4['halo_ring'].min()}"
    assert s4["total_light"].min() >= -1e-6, f"Total light negative: {s4['total_light'].min()}"
    print(f"  [Stage 4 Invariant] Halation DC unity (diffuse sum={s4['k_diff_sum']:.4f}, TIR sum={s4['k_tir_sum']:.4f}), Total light flux >= 0 -> PASS")

    # Stage 5: Phosphor Saturation & Output Encoding
    comp = s5["comp"]
    out_rgb = s5["out_rgb"]
    assert comp.min() >= -1e-6, f"Saturation compression negative: {comp.min()}"
    assert out_rgb.dtype == np.uint8, f"Output dtype must be uint8, got {out_rgb.dtype}"
    assert ref_bgr.shape == (rgb_lin.shape[0], rgb_lin.shape[1], 3), f"Final image shape mismatch: {ref_bgr.shape}"
    print(f"  [Stage 5 Invariant] Saturation comp in [{comp.min():.3f}, {comp.max():.3f}], Output uint8 in [{out_rgb.min()}, {out_rgb.max()}] -> PASS")
    print(f"  [Stage 1-5 Invariant Validation PASSED] All 5 intermediate pipeline tensors and parameter bounds verified.")
    return True

def main():
    parser = argparse.ArgumentParser(description="Deterministic Procedural CRT Reference Generator")
    parser.add_argument("--input", "-i", required=True, help="Input 240p image (PNG/JPG)")
    parser.add_argument("--config", "-c", default=None, help="Path to crt_reference_spec.json")
    parser.add_argument("--output", "-o", required=True, help="Path to write output reference image (960x720)")
    parser.add_argument("--verify", action="store_true", help="Verify stage-by-stage invariants and checksum against specification test vectors")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"[Error] Input image not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    spec_path = args.config
    if not spec_path:
        default_candidates = [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "crt_reference_spec.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_documents", "paper_springer", "crt_reference_spec.json")
        ]
        for c in default_candidates:
            if os.path.exists(c):
                spec_path = c
                break
    elif not os.path.exists(spec_path):
        for candidate in [
            os.path.join(os.path.dirname(os.path.abspath(__file__)), spec_path),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_documents", "paper_springer", spec_path)
        ]:
            if os.path.exists(candidate):
                spec_path = candidate
                break

    spec = None
    if spec_path and os.path.exists(spec_path):
        spec = load_spec(spec_path)
        print(f"[Config] Loaded specification from {spec_path}")
    elif args.config:
        print(f"[Error] Config file not found: {args.config}", file=sys.stderr)
        if args.verify:
            sys.exit(1)

    in_bgr = cv2.imread(args.input)
    if in_bgr is None:
        print(f"[Error] Failed to read input image: {args.input}", file=sys.stderr)
        sys.exit(1)

    if args.verify:
        ref_bgr, stages = generate_procedural_reference(in_bgr, spec, return_stages=True)
    else:
        ref_bgr = generate_procedural_reference(in_bgr, spec)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    cv2.imwrite(args.output, ref_bgr)
    print(f"[Success] Generated procedural reference ({ref_bgr.shape[1]}x{ref_bgr.shape[0]}) -> {args.output}")

    # Checksum calculation & verification
    _, buf = cv2.imencode('.png', ref_bgr)
    ref_sha256 = hashlib.sha256(buf).hexdigest()
    print(f"[Checksum] PNG SHA-256: {ref_sha256}")

    if args.verify:
        print("\n--- Executing Stage-by-Stage Intermediate Tensor Verification ---")
        verify_procedural_stages(in_bgr, spec, ref_bgr, stages)

        if not spec or "validation_checksums" not in spec:
            print("[Verification ERROR] --verify requested but no specification containing validation_checksums was loaded.", file=sys.stderr)
            sys.exit(2)
        test_vectors = spec["validation_checksums"].get("canonical_test_vectors", {})
        input_basename = os.path.basename(args.input)
        if input_basename not in test_vectors:
            print(f"[Verification ERROR] Input vector '{input_basename}' is not in canonical_test_vectors {list(test_vectors.keys())}.", file=sys.stderr)
            sys.exit(2)
        expected = test_vectors[input_basename]
        if ref_sha256 == expected:
            print(f"[Verification PASSED] Exact bit-level match for canonical vector {input_basename}")
        else:
            print(f"[Verification FAILED] Expected {expected}, got {ref_sha256}", file=sys.stderr)
            sys.exit(2)

if __name__ == "__main__":
    main()
