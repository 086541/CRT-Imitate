"""
evaluate_external_baselines.py - Evaluate RetroArch Native Baseline Shaders Against Canonical Reference

Evaluates official RetroArch baseline shader captures (CRT-Royale, CRT-Guest-Advanced, CRT-Lottes)
against the specification-informed procedural CRT reference model across the 8 independent stimuli (I1-I8)
at native 960x720 resolution in both:
1. Raw pixel domain
2. 7x7 Gaussian-prefiltered domain (sigma = 1.2)

Reproduces the baseline rows of Table 1 (tab:quality_res) on discrete and integrated GPU platforms.
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "reproduction", "scripts"))

import color_science_util as csu
from generate_reference import generate_procedural_reference, load_spec

DGPU_NATIVE_DIR = os.path.join(ROOT, "reproduction", "data", "benchmarks", "four_native_20260915_214106")
IGPU_NATIVE_DIR = os.path.join(ROOT, "reproduction", "data", "benchmarks", "igpu_quality_renders")
STIMULI_DIR = os.path.join(ROOT, "reproduction", "data", "stimuli")
DGPU_JSON = os.path.join(ROOT, "reproduction", "data", "benchmarks", "dgpu_independent_quality_evaluation.json")
IGPU_JSON = os.path.join(ROOT, "reproduction", "data", "benchmarks", "igpu_independent_quality_evaluation.json")

SCENES = [
    'I1_Grayscale_Stairs', 'I2_Saturation_Gamut', 'I3_Nyquist_Grid',
    'I4_Impulse_Points', 'I5_Low_Luminance_Ramp', 'I6_Full_Color_Ramps',
    'I7_Diagonal_Crosshatch', 'I8_Synthetic_Text_UI'
]

METHODS = [
    ("CRT_Royale", "CRT-Royale"),
    ("CRT_Guest_Advanced", "CRT-Guest-Advanced"),
    ("CRT_Lottes", "CRT-Lottes")
]

def calc_psnr(im1, im2):
    mse = np.mean((im1.astype(np.float64) - im2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))

def calc_ssim(im1, im2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    im1 = im1.astype(np.float64)
    im2 = im2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(im1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(im2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(im1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(im2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(im1 * im2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(np.mean(ssim_map))

def run_evaluation(renders_dir, spec):
    k = cv2.getGaussianKernel(7, 1.2)
    filt = np.outer(k, k.transpose())
    results = {}

    for m_key, m_name in METHODS:
        results[m_key] = {"raw": {"psnr": [], "ssim": [], "delta_e00": []},
                          "filtered": {"psnr": [], "ssim": [], "delta_e00": []}}
        for s_name in SCENES:
            in_path = os.path.join(STIMULI_DIR, f"{s_name}.png")
            im_in = cv2.imread(in_path)
            if im_in is None:
                raise FileNotFoundError(f"Missing input stimulus: {in_path}")
            ref = generate_procedural_reference(im_in, spec)

            render_path = os.path.join(renders_dir, f"{m_key}_{s_name}.png")
            if not os.path.exists(render_path):
                raise FileNotFoundError(f"Missing native render: {render_path}")
            im_m = cv2.imread(render_path)

            # Raw metrics
            results[m_key]["raw"]["psnr"].append(calc_psnr(im_m, ref))
            results[m_key]["raw"]["ssim"].append(calc_ssim(im_m, ref))
            results[m_key]["raw"]["delta_e00"].append(csu.calc_image_ciede2000(im_m, ref))

            # 7x7 Filtered metrics
            im_m_flt = cv2.filter2D(im_m.astype(np.float64), -1, filt)
            ref_flt = cv2.filter2D(ref.astype(np.float64), -1, filt)
            results[m_key]["filtered"]["psnr"].append(calc_psnr(im_m_flt, ref_flt))
            results[m_key]["filtered"]["ssim"].append(calc_ssim(im_m_flt, ref_flt))
            results[m_key]["filtered"]["delta_e00"].append(csu.calc_image_ciede2000(im_m_flt, ref_flt))

    summary = {}
    for m_key in results:
        summary[m_key] = {
            "n": len(SCENES),
            "raw": {
                "psnr": {"mean": float(np.mean(results[m_key]["raw"]["psnr"])), "std_pop": float(np.std(results[m_key]["raw"]["psnr"]))},
                "ssim": {"mean": float(np.mean(results[m_key]["raw"]["ssim"])), "std_pop": float(np.std(results[m_key]["raw"]["ssim"]))},
                "delta_e00": {"mean": float(np.mean(results[m_key]["raw"]["delta_e00"])), "std_pop": float(np.std(results[m_key]["raw"]["delta_e00"]))},
            },
            "filtered": {
                "psnr": {"mean": float(np.mean(results[m_key]["filtered"]["psnr"])), "std_pop": float(np.std(results[m_key]["filtered"]["psnr"]))},
                "ssim": {"mean": float(np.mean(results[m_key]["filtered"]["ssim"])), "std_pop": float(np.std(results[m_key]["filtered"]["ssim"]))},
                "delta_e00": {"mean": float(np.mean(results[m_key]["filtered"]["delta_e00"])), "std_pop": float(np.std(results[m_key]["filtered"]["delta_e00"]))},
            }
        }
    return summary

def print_baseline_table():
    dgpu = json.load(open(DGPU_JSON, "r", encoding="utf-8")) if os.path.exists(DGPU_JSON) else {}
    igpu = json.load(open(IGPU_JSON, "r", encoding="utf-8")) if os.path.exists(IGPU_JSON) else {}

    print("\n" + "=" * 105)
    print("RETROARCH EXTERNAL BASELINES QUALITY BENCHMARK (Table 1 Baseline Rows)")
    print("Reference: Specification-informed procedural CRT reference model (960x720)")
    print("=" * 105)
    hdr = f"{'Method':<22} | {'Domain':<18} | {'PSNR (dB)':<18} | {'SSIM':<18} | {'CIEDE2000 (ΔE00)':<18}"
    print(hdr)
    print("-" * len(hdr))

    print("[Discrete GPU Platform (NVIDIA GeForce RTX 5070 Ti Laptop GPU)]")
    for m_key, m_name in METHODS:
        for dom, dom_label in [("raw", "Raw"), ("filtered", "7x7, σ=1.2")]:
            row = dgpu.get(m_key, {}).get(dom, {})
            p_m, p_s = row.get("psnr", {}).get("mean", 0.0), row.get("psnr", {}).get("std_pop", 0.0)
            s_m, s_s = row.get("ssim", {}).get("mean", 0.0), row.get("ssim", {}).get("std_pop", 0.0)
            d_m, d_s = row.get("delta_e00", {}).get("mean", 0.0), row.get("delta_e00", {}).get("std_pop", 0.0)
            print(f"  {m_name:<20} | {dom_label:<18} | {p_m:>6.3f} ± {p_s:<6.3f} | {s_m:>6.5f} ± {s_s:<6.5f} | {d_m:>6.3f} ± {d_s:<6.3f}")

    print("-" * len(hdr))
    print("[Integrated GPU Platform (AMD Radeon Graphics)]")
    for m_key, m_name in METHODS:
        for dom, dom_label in [("raw", "Raw"), ("filtered", "7x7, σ=1.2")]:
            row = igpu.get("macro_averages", {}).get(m_key, {}).get(dom, {}) if "macro_averages" in igpu else {}
            if not row and "per_scene" in igpu:
                psnr_l = [igpu["per_scene"][s][m_key][dom]["psnr"] for s in igpu["per_scene"] if m_key in igpu["per_scene"][s]]
                ssim_l = [igpu["per_scene"][s][m_key][dom]["ssim"] for s in igpu["per_scene"] if m_key in igpu["per_scene"][s]]
                de_l = [igpu["per_scene"][s][m_key][dom]["delta_e00"] for s in igpu["per_scene"] if m_key in igpu["per_scene"][s]]
                p_m, p_s = float(np.mean(psnr_l)), float(np.std(psnr_l))
                s_m, s_s = float(np.mean(ssim_l)), float(np.std(ssim_l))
                d_m, d_s = float(np.mean(de_l)), float(np.std(de_l))
            else:
                p_m, p_s = row.get("psnr", {}).get("mean", 0.0), row.get("psnr", {}).get("std_pop", 0.0)
                s_m, s_s = row.get("ssim", {}).get("mean", 0.0), row.get("ssim", {}).get("std_pop", 0.0)
                d_m, d_s = row.get("delta_e00", {}).get("mean", 0.0), row.get("delta_e00", {}).get("std_pop", 0.0)
            print(f"  {m_name:<20} | {dom_label:<18} | {p_m:>6.3f} ± {p_s:<6.3f} | {s_m:>6.5f} ± {s_s:<6.5f} | {d_m:>6.3f} ± {d_s:<6.3f}")
    print("=" * 105)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recompute", action="store_true", help="Re-evaluate all 8 native captures against procedural reference (~30s)")
    args = parser.parse_args()

    spec = load_spec("crt_reference_spec.json")

    if args.recompute or not os.path.exists(DGPU_JSON):
        print(f"[External Baselines] Evaluating dGPU native captures in {DGPU_NATIVE_DIR}...")
        dgpu_res = run_evaluation(DGPU_NATIVE_DIR, spec)
        with open(DGPU_JSON, "w", encoding="utf-8") as f:
            json.dump(dgpu_res, f, indent=2)
        print(f"[External Baselines] Saved dGPU results to {DGPU_JSON}")

    print_baseline_table()

if __name__ == "__main__":
    main()
