#!/usr/bin/env python3
"""
evaluate_independent_testset.py - Evaluate Variants A-D on 8 Independent Test Stimuli

Stage 2 of JRTIP Follow-up Experimental Protocol (Freeze ID: crt-jrtip-stage1-freeze-2026-09-12).
Evaluates 8 unseen programmatic stimuli (I1-I8) generated with fixed seed=20260912.
Variant C parameters are STRICTLY LOCKED: g(L) = 0.35 + 0.65 * clamp(10.0 * L^2.892 * exp(-3.562 * L), 0, 1).
No tuning or adaptation is performed on these stimuli.

Epistemological note:
Evaluates reference consistency with the procedural CRT reference.
Does NOT constitute physical CRT hardware ground truth verification.
"""

import os
if 'SHIM_MCCOMPAT' not in os.environ:
    os.environ['SHIM_MCCOMPAT'] = '0x800000001'

import sys
import json
import hashlib
import re
import numpy as np
import cv2
from PIL import Image
import moderngl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHADER_DIR = os.path.join(ROOT, "shaders")
INDEPENDENT_STIMULI_DIR = os.path.join(ROOT, "reproduction", "data", "stimuli")
OUT_DIR = os.path.join(ROOT, "reproduction", "data", "benchmarks", "independent")
RENDERS_DIR = os.path.join(OUT_DIR, "renders")
OUT_JSON = os.path.join(OUT_DIR, "independent_test_evaluation.json")
STIMULI_MANIFEST = os.path.join(INDEPENDENT_STIMULI_DIR, "independent_stimuli_manifest.json")

os.makedirs(RENDERS_DIR, exist_ok=True)

# Import color science utilities
sys.path.insert(0, os.path.join(ROOT, "reproduction", "scripts"))
import color_science_util as csu

def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def replace_shader_marker(source, pattern, replacement, *, variant, marker):
    matches = re.findall(pattern, source, flags=re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"{variant}: expected exactly one {marker} marker, found {len(matches)}")
    return re.sub(pattern, replacement, source, count=1, flags=re.MULTILINE)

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

# Canonical Specification-Informed CRT Reference Generator (960x720)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from generate_reference import generate_procedural_reference, load_spec

SPEC_PATH = os.path.join(ROOT, "crt_reference_spec.json")
if not os.path.exists(SPEC_PATH):
    SPEC_PATH = os.path.join(ROOT, "paper_documents", "paper_springer", "crt_reference_spec.json")
CANONICAL_SPEC = load_spec(SPEC_PATH)
if CANONICAL_SPEC is None:
    raise FileNotFoundError(f"Failed to load canonical reference spec from {SPEC_PATH}")

def generate_crt_reference(im_240p):
    return generate_procedural_reference(im_240p, CANONICAL_SPEC)

def slang_to_glsl_pass0(slang_code):
    lines = slang_code.splitlines()
    out = ["#version 330", "precision highp float;"]
    uniforms = """
uniform vec4 SourceSize;
uniform vec4 OriginalSize;
uniform vec4 OutputSize;
uniform sampler2D Source;
uniform sampler2D OriginalHistory1;
uniform sampler2D BeamPassFeedback;
uniform sampler2D NeuralWeights;

uniform float SPOT_BLOOM;
uniform float DITHER_BLEND;
uniform float SCANLINE_FLOOR;
uniform float PHOSPHOR_DECAY;
uniform float PHOSPHOR_G_TRAIL;
uniform float PHOSPHOR_TRAIL_EXP;
uniform float GAMMA_IN;
uniform float BEAM_ANALOG_SIGMA;
uniform float BEAM_WIDTH_X;
uniform float EDGE_FOCUS_X;
uniform float EDGE_FOCUS_Y;
uniform float FRAME_TIME_MS;
uniform float VIEW_DISTANCE_M;
uniform float SCREEN_WIDTH_M;
uniform float VM_GAIN;
uniform float V_APERTURE_GAIN;

in vec2 vTexCoord;
out vec4 FragColor;
"""
    out.append(uniforms)
    in_fragment = False
    for line in lines:
        if "#pragma stage fragment" in line:
            in_fragment = True
            continue
        if not in_fragment:
            continue
        if line.strip().startswith("layout") or line.strip().startswith("#pragma") or line.strip().startswith("#version"):
            continue
        if "uniform Push" in line or "uniform UBO" in line:
            continue
        line = line.replace("params.", "").replace("global.SourceSize", "SourceSize").replace("global.OriginalSize", "OriginalSize")
        out.append(line)
    return "\n".join(out)

def slang_to_glsl_pass1(slang_code):
    lines = slang_code.splitlines()
    out = ["#version 330", "precision highp float;"]
    uniforms = """
uniform vec4 SourceSize;
uniform vec4 OriginalSize;
uniform vec4 OutputSize;
uniform sampler2D Source;

uniform float BRIGHTNESS;
uniform float BACKLIGHT_MATCH;
uniform float MASK_BLOOM;
uniform float HALATION;
uniform float MICRO_GLOW;
uniform float SUBPIXEL_CROSSTALK;
uniform float EXPOSURE;
uniform float GAMMA_OUT;
uniform float VIEW_DISTANCE_M;
uniform float SCREEN_WIDTH_M;

in vec2 vTexCoord;
out vec4 FragColor;
"""
    out.append(uniforms)
    in_fragment = False
    for line in lines:
        if "#pragma stage fragment" in line:
            in_fragment = True
            continue
        if not in_fragment:
            continue
        if line.strip().startswith("layout") or line.strip().startswith("#pragma") or line.strip().startswith("#version"):
            continue
        if "uniform Push" in line or "uniform UBO" in line:
            continue
        line = line.replace("params.", "").replace("global.SourceSize", "SourceSize").replace("global.OriginalSize", "OriginalSize")
        out.append(line)
    return "\n".join(out)

QUAD_VERT = """#version 330
in vec2 in_pos;
out vec2 vTexCoord;
void main() {
    vTexCoord = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

def safe_set(prog, k, v):
    if k in prog:
        prog[k].value = v

UNIFORMS_PASS0 = {
    'SPOT_BLOOM': 0.20,
    'DITHER_BLEND': 0.35,
    'SCANLINE_FLOOR': 0.15,
    'PHOSPHOR_DECAY': 0.00,
    'PHOSPHOR_G_TRAIL': 1.30,
    'PHOSPHOR_TRAIL_EXP': 0.85,
    'GAMMA_IN': 2.40,
    'BEAM_ANALOG_SIGMA': 0.32,
    'BEAM_WIDTH_X': 0.20,  # Exactly aligned with crt-hierarchical-downsampled.slangp
    'EDGE_FOCUS_X': 0.12,
    'EDGE_FOCUS_Y': 0.08,
    'FRAME_TIME_MS': 16.666,
    'VIEW_DISTANCE_M': 2.00,
    'SCREEN_WIDTH_M': 0.589,
    'VM_GAIN': 0.20,       # Exactly aligned with crt-hierarchical-downsampled.slangp
    'V_APERTURE_GAIN': 0.18 # Exactly aligned with crt-hierarchical-downsampled.slangp
}

UNIFORMS_PASS1 = {
    'BRIGHTNESS': 1.00,
    'BACKLIGHT_MATCH': 0.00,
    'MASK_BLOOM': 0.70,
    'HALATION': 0.005,
    'MICRO_GLOW': 0.28,
    'SUBPIXEL_CROSSTALK': 0.035,
    'EXPOSURE': 1.40,
    'GAMMA_OUT': 2.40,
    'VIEW_DISTANCE_M': 2.00,
    'SCREEN_WIDTH_M': 0.589
}

def setup_uniforms_pass0(prog, w, h):
    safe_set(prog, 'SourceSize', (float(w), float(h), 1.0 / w, 1.0 / h))
    safe_set(prog, 'OriginalSize', (float(w), float(h), 1.0 / w, 1.0 / h))
    safe_set(prog, 'OutputSize', (float(w * 2), float(h * 4), 1.0 / (w * 2), 1.0 / (h * 4)))
    safe_set(prog, 'Source', 0)
    safe_set(prog, 'OriginalHistory1', 0)
    safe_set(prog, 'BeamPassFeedback', 0)
    safe_set(prog, 'NeuralWeights', 1)
    for k, v in UNIFORMS_PASS0.items():
        safe_set(prog, k, v)

def setup_uniforms_pass1(prog1, w, h, out_w=960, out_h=720):
    safe_set(prog1, 'SourceSize', (float(w * 2), float(h * 4), 1.0 / (w * 2), 1.0 / (h * 4)))
    safe_set(prog1, 'OriginalSize', (float(w), float(h), 1.0 / w, 1.0 / h))
    safe_set(prog1, 'OutputSize', (float(out_w), float(out_h), 1.0 / out_w, 1.0 / out_h))
    safe_set(prog1, 'Source', 0)
    for k, v in UNIFORMS_PASS1.items():
        safe_set(prog1, k, v)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", "-o", default=None, help="Path to output JSON")
    args = parser.parse_args()

    print("[Stage 2] Initializing ModernGL...")
    ctx = moderngl.create_context(standalone=True)
    renderer = ctx.info['GL_RENDERER']
    vendor = ctx.info['GL_VENDOR']
    print(f"  GPU: {renderer} ({vendor})")

    if args.output:
        target_out_json = args.output
        target_renders_dir = RENDERS_DIR
    elif "AMD" in renderer or "Radeon" in renderer or "Intel" in renderer:
        target_out_json = os.path.join(OUT_DIR, "igpu_independent_test_evaluation.json")
        target_renders_dir = os.path.join(OUT_DIR, "igpu_renders")
    else:
        target_out_json = OUT_JSON
        target_renders_dir = RENDERS_DIR
    os.makedirs(target_renders_dir, exist_ok=True)

    quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype='f4')
    vbo = ctx.buffer(quad)

    variants_info = {
        "Variant_A_Neural_16bit": {
            "name": "Ours Neural 16-bit (High Precision)",
            "description": "Two-pass neural shader with 16-bit fixed-point weight texture.",
            "slang_file": "crt-neural-downsample-pass0-16bit.slang",
            "weights_file": "neural_weights_16bit.png",
            "pass1_file": "crt-neural-downsample-pass1-16bit.slang",
            "mod_type": "neural_16bit"
        },
        "Variant_B_Neural_8bit": {
            "name": "Ours Neural 8-bit (Quantized Legacy)",
            "description": "Two-pass neural shader with 8-bit single-channel quantized weight texture.",
            "slang_file": "crt-neural-downsample-pass0.slang",
            "weights_file": "neural_weights.png",
            "pass1_file": "crt-neural-downsample-pass1.slang",
            "mod_type": "neural_8bit"
        },
        "Variant_C_Hierarchical": {
            "name": "Hierarchical Empirical Closed-Form (13 Parameters)",
            "description": "Zero-texture ALU closed form with hierarchical empirical formulation.",
            "slang_file": "crt-hierarchical-downsample-pass0.slang",
            "weights_file": None,
            "pass1_file": "crt-hierarchical-downsample-pass1.slang",
            "mod_type": "hierarchical"
        },
        "Variant_D_Fixed_Gain": {
            "name": "Fixed-Gain Analytical Baseline (Gain=1.0)",
            "description": "Analytical baseline with dynamic luminance gain locked to 1.0; blooming, velocity modulation, and scanline envelopes remain active.",
            "slang_file": "crt-analytical-downsample-pass0.slang",
            "weights_file": None,
            "pass1_file": "crt-analytical-downsample-pass1.slang",
            "mod_type": "fixed_gain"
        }
    }

    programs_pass0 = {}
    programs_pass1 = {}
    for v_key, v_info in variants_info.items():
        slang_path = os.path.join(SHADER_DIR, v_info["slang_file"])
        slang_src = open(slang_path, "r", encoding="utf-8").read()
        if v_info["mod_type"] == "fixed_gain":
            slang_src = replace_shader_marker(slang_src,
                r"^\s*float dyn_gain = 0\.35 \+ 0\.65 \* clamp\(distilled, 0\.0, 1\.0\);$",
                "    float dyn_gain = 1.0;",
                variant=v_key, marker="dynamic gain")
        glsl_src = slang_to_glsl_pass0(slang_src)
        prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=glsl_src)
        vao = ctx.vertex_array(prog, [(vbo, '2f', 'in_pos')])
        tex_obj = None
        if v_info["weights_file"]:
            w_path = os.path.join(SHADER_DIR, v_info["weights_file"])
            w_img = Image.open(w_path).convert("RGBA")
            tex_obj = ctx.texture(w_img.size, 4, w_img.tobytes())
        programs_pass0[v_key] = {"prog": prog, "vao": vao, "weights_tex": tex_obj}
        pass1_path = os.path.join(SHADER_DIR, v_info["pass1_file"])
        pass1_src = open(pass1_path, "r", encoding="utf-8").read()
        pass1_prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass1(pass1_src))
        programs_pass1[v_key] = {"prog": pass1_prog, "vao": ctx.vertex_array(pass1_prog, [(vbo, '2f', 'in_pos')])}

    # Load exactly the frozen I1-I8 set from the manifest.  Other files in
    # this directory, such as the standalone S3 benchmark, are separate
    # assets and must not silently enter this evaluation.
    with open(STIMULI_MANIFEST, "r", encoding="utf-8") as f:
        stimuli_manifest = json.load(f)
    stimuli_files = sorted(stimuli_manifest["stimuli"])
    missing = [f for f in stimuli_files if not os.path.isfile(os.path.join(INDEPENDENT_STIMULI_DIR, f))]
    if missing:
        raise FileNotFoundError(f"Missing stimuli listed in manifest: {missing}")
    print(f"[Stage 2] Found {len(stimuli_files)} independent stimuli.")

    results = {
        "scope": "Stage 2 Generalization Evaluation on Unseen Programmatic Stimuli",
        "epistemological_claim": "These independent stimuli verify that reference consistency with the procedural CRT model remains stable across unseen programmatic patterns. Because the reference is a procedural model, this does NOT constitute physical CRT hardware ground truth verification.",
        "protocol": {
            "evaluation_resolution": [960, 720],
            "reference": "Canonical specification-informed procedural CRT reference model (blurred with Gaussian 7x7, sigma=1.2)",
            "pipeline": "Two-pass Slang-to-GLSL shader pipeline (640x960 Pass 0 -> 960x720 Pass 1)",
            "metrics": ["PSNR", "SSIM", "CIEDE2000 whole_frame", "CTR (I3 Nyquist)"],
            "preset_aligned": True,
            "preset_reference": "shaders/crt-hierarchical-downsampled.slangp"
        },
        "active_parameters": {
            "pass0": UNIFORMS_PASS0,
            "pass1": UNIFORMS_PASS1
        },
        "shader_sources": {
            f: sha256_file(os.path.join(SHADER_DIR, f))
            for f in sorted(os.listdir(SHADER_DIR))
            if f.endswith(('.slang', '.slangp', '.png'))
        },
        "reference_spec": {
            "spec_file": os.path.basename(SPEC_PATH),
            "spec_sha256": sha256_file(SPEC_PATH),
            "version": CANONICAL_SPEC.get("version"),
            "title": CANONICAL_SPEC.get("title")
        },
        "device_info": {
            "renderer": renderer,
            "vendor": vendor,
            "version": ctx.info.get('GL_VERSION', '')
        },
        "reproduction_provenance": {
            "evaluate_independent_testset.py": sha256_file(os.path.abspath(__file__)),
            "generate_reference.py": sha256_file(os.path.join(ROOT, "generate_reference.py")),
            "color_science_util.py": sha256_file(os.path.join(ROOT, "reproduction", "scripts", "color_science_util.py")),
            "crt_reference_spec.json": sha256_file(SPEC_PATH)
        },
        "stimuli_manifest": os.path.relpath(STIMULI_MANIFEST, ROOT).replace("\\", "/"),
        "per_scene": {},
        "macro_averages": {},
        "ctr_analysis": {}
    }

    # Evaluation loop
    for s_file in stimuli_files:
        s_name = os.path.splitext(s_file)[0]
        s_path = os.path.join(INDEPENDENT_STIMULI_DIR, s_file)
        in_bgr = cv2.imread(s_path)
        assert in_bgr is not None
        h_s, w_s = in_bgr.shape[:2]
        in_rgba = cv2.cvtColor(in_bgr, cv2.COLOR_BGR2RGBA)

        # Procedural reference
        raw_ref = generate_crt_reference(in_bgr)
        ref_blurred = cv2.GaussianBlur(raw_ref, (7, 7), 1.2)

        results["per_scene"][s_name] = {
            "file": s_file,
            "sha256": sha256_file(s_path),
            "size": [w_s, h_s],
            "variants": {}
        }

        # Textures & Framebuffers
        in_tex = ctx.texture((w_s, h_s), 4, in_rgba[::-1, :, :].copy().tobytes())
        p0_tex = ctx.texture((w_s * 2, h_s * 4), 4, dtype='f2')
        p0_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        fbo_p0 = ctx.framebuffer(color_attachments=[p0_tex])

        # 960x720 evaluation FBO
        eval_tex = ctx.texture((960, 720), 4, dtype='f1')
        fbo_eval = ctx.framebuffer(color_attachments=[eval_tex])

        for v_key, v_data in programs_pass0.items():
            prog0 = v_data["prog"]
            vao0 = v_data["vao"]
            w_tex = v_data["weights_tex"]
            prog1 = programs_pass1[v_key]["prog"]
            vao1 = programs_pass1[v_key]["vao"]
            setup_uniforms_pass0(prog0, w_s, h_s)
            setup_uniforms_pass1(prog1, w_s, h_s, 960, 720)

            # Pass 0
            fbo_p0.use()
            in_tex.use(0)
            if w_tex:
                w_tex.use(1)
            vao0.render(moderngl.TRIANGLE_STRIP)

            # Pass 1
            fbo_eval.use()
            p0_tex.use(0)
            vao1.render(moderngl.TRIANGLE_STRIP)
            ctx.finish()

            # Read back 960x720 output
            raw = fbo_eval.read(components=4)
            img_arr = np.frombuffer(raw, dtype=np.uint8).reshape((720, 960, 4))
            out_bgr = cv2.cvtColor(img_arr[::-1, :, :3], cv2.COLOR_RGB2BGR)

            # Save render
            render_filename = f"independent_{v_key}_{s_name}.png"
            render_path = os.path.join(target_renders_dir, render_filename)
            cv2.imwrite(render_path, out_bgr)

            # Evaluate metrics against the procedural CRT reference
            reduced = cv2.GaussianBlur(out_bgr, (7, 7), 1.2)
            psnr_val = calc_psnr(reduced, ref_blurred)
            ssim_val = calc_ssim(reduced, ref_blurred)
            de00_val = csu.calc_image_ciede2000(reduced, ref_blurred)

            results["per_scene"][s_name]["variants"][v_key] = {
                "psnr": float(psnr_val),
                "ssim": float(ssim_val),
                "delta_e00": float(de00_val),
                "render_file": render_filename,
                "render_sha256": sha256_file(render_path)
            }

            # CTR evaluation specifically on I3_Nyquist_Grid
            if s_name == "I3_Nyquist_Grid":
                # Quadrant 1 (top-left: horizontal scanlines) & Quadrant 2 (top-right: vertical lines)
                out_rgb_norm = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
                # Central horizontal slice of Quadrant 2 (x: 540 to 900, y: 180) -> Green channel
                v_slice = out_rgb_norm[180, 540:900, 1]
                v_peak = float(np.max(v_slice))
                v_valley = float(np.min(v_slice))
                v_ctr = float((v_peak - v_valley) / max(v_peak + v_valley, 1e-4))

                # Central vertical slice of Quadrant 1 (x: 240, y: 60 to 300) -> Green channel
                h_slice = out_rgb_norm[60:300, 240, 1]
                h_peak = float(np.max(h_slice))
                h_valley = float(np.min(h_slice))
                h_ctr = float((h_peak - h_valley) / max(h_peak + h_valley, 1e-4))

                overshoot_v = float(max(v_peak - 1.0, 0.0))
                overshoot_h = float(max(h_peak - 1.0, 0.0))

                if v_key not in results["ctr_analysis"]:
                    results["ctr_analysis"][v_key] = {}
                results["ctr_analysis"][v_key] = {
                    "vertical_grid_ctr": v_ctr,
                    "vertical_grid_peak": v_peak,
                    "vertical_grid_valley": v_valley,
                    "vertical_overshoot": overshoot_v,
                    "horizontal_scanline_ctr": h_ctr,
                    "horizontal_scanline_peak": h_peak,
                    "horizontal_scanline_valley": h_valley,
                    "horizontal_overshoot": overshoot_h
                }

        render_hashes = [results["per_scene"][s_name]["variants"][k]["render_sha256"] for k in variants_info]
        if len(set(render_hashes)) < 2:
            raise RuntimeError(f"{s_name}: all variant renders have the same SHA-256")

        print(f"  [Done] Evaluated {s_name} across all {len(variants_info)} variants.")

    # Compute macro averages across 8 independent scenes
    for v_key in variants_info.keys():
        psnr_list = [results["per_scene"][s]["variants"][v_key]["psnr"] for s in results["per_scene"]]
        ssim_list = [results["per_scene"][s]["variants"][v_key]["ssim"] for s in results["per_scene"]]
        de00_list = [results["per_scene"][s]["variants"][v_key]["delta_e00"] for s in results["per_scene"]]
        results["macro_averages"][v_key] = {
            "psnr_mean": float(np.mean(psnr_list)),
            "psnr_std": float(np.std(psnr_list)),
            "ssim_mean": float(np.mean(ssim_list)),
            "ssim_std": float(np.std(ssim_list)),
            "delta_e00_mean": float(np.mean(de00_list)),
            "delta_e00_std": float(np.std(de00_list))
        }

    with open(target_out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[Stage 2] Saved full independent evaluation to {target_out_json}")

    # Print summary table
    print("\n" + "=" * 105)
    print("STAGE 2 INDEPENDENT TESTSET EVALUATION SUMMARY (8 PROGRAMMATIC STIMULI)")
    print("=" * 105)
    hdr = f"{'Variant':<32} | {'PSNR Mean (dB)':<16} | {'SSIM Mean':<12} | {'ΔE00 Mean':<12} | {'I3 Scanline CTR':<16}"
    print(hdr)
    print("-" * len(hdr))
    for v_key in variants_info.keys():
        m = results["macro_averages"][v_key]
        ctr_val = results["ctr_analysis"].get(v_key, {}).get("horizontal_scanline_ctr", 0.0)
        print(f"{v_key:<32} | {m['psnr_mean']:>6.2f} ± {m['psnr_std']:<6.2f} | {m['ssim_mean']:>6.4f} ± {m['ssim_std']:<4.4f} | {m['delta_e00_mean']:>6.2f} ± {m['delta_e00_std']:<5.2f} | {ctr_val:>14.4f}")
    print("=" * 105)

if __name__ == "__main__":
    main()
