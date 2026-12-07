"""
Benchmark 4K GPU timing using OpenGL timer queries (GL_TIME_ELAPSED).
Measures 300 frames (reported as 3 batches of 100) after 30 warmup frames at
 3840x2160. Each pass draw has its own GPU timer query; queries are resolved
 in bounded groups and frame totals are sums of same-frame pass measurements.
"""

import os
os.environ['SHIM_MCCOMPAT'] = '0x800000001'
os.environ['__NV_PRIME_RENDER_OFFLOAD'] = '1'
os.environ['__GLX_VENDOR_LIBRARY_NAME'] = 'nvidia'

import sys
import json
import hashlib
import argparse
import numpy as np
import moderngl
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHADER_DIR = os.path.join(ROOT, "shaders")
OUT_JSON = os.path.join(ROOT, "reproduction", "data", "benchmarks", "final_pipeline_timing.json")

sys.path.insert(0, os.path.join(ROOT, "reproduction", "scripts"))
from evaluate_independent_testset import (
    slang_to_glsl_pass0, slang_to_glsl_pass1, QUAD_VERT, safe_set, setup_uniforms_pass0, replace_shader_marker
)
from gpu_timing import measure_pass_pipeline

def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def compute_stats(times_ms, batch_count=3, frames_per_batch=100):
    times_arr = np.array(times_ms)
    batch_means = [float(np.mean(times_arr[i*frames_per_batch:(i+1)*frames_per_batch])) for i in range(batch_count)]
    inter_batch_std = float(np.std(batch_means))
    inter_batch_var = float(np.var(batch_means))
    return {
        "sample_count": len(times_ms),
        "mean_ms": float(np.mean(times_arr)),
        "median_ms": float(np.median(times_arr)),
        "p95_ms": float(np.percentile(times_arr, 95)),
        "p99_ms": float(np.percentile(times_arr, 99)),
        "min_ms": float(np.min(times_arr)),
        "max_ms": float(np.max(times_arr)),
        "std_ms": float(np.std(times_arr)),
        "batch_means_ms": batch_means,
        "inter_batch_std_ms": inter_batch_std,
        "inter_batch_variance": inter_batch_var
    }

def print_frozen_table1(frozen_path, label):
    if not os.path.exists(frozen_path):
        print(f"[Warning] Frozen dataset not found: {frozen_path}")
        return
    with open(frozen_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"\n[{label}] ({os.path.basename(frozen_path)})")
    print(f"{'Variant':<25} | {'Total Mean (ms)':<15} | {'Median (ms)':<12} | {'P95 (ms)':<10} | {'Pass0 Mean (ms)':<15}")
    print("-" * 80)
    for v_key, v_data in data["variants"].items():
        st = v_data["statistics"]["gpu_pipeline_total"]
        sp = v_data["statistics"].get("gpu_pass0", v_data["statistics"].get("gpu_pass0_diagnostic"))
        print(f"{v_key:<25} | {st['mean_ms']:.4f} ± {st['std_ms']:.4f} | {st['median_ms']:.4f}      | {st['p95_ms']:.4f}     | {sp['mean_ms']:.4f}")

def main():
    parser = argparse.ArgumentParser(description="4K GPU Timing Benchmark")
    parser.add_argument("--output", "-o", default=None, help="Path to output JSON")
    parser.add_argument("--overwrite-frozen", action="store_true", help="Explicitly overwrite publication frozen benchmark JSON")
    parser.add_argument("--skip-live", action="store_true", help="Skip live GPU timer queries, display verified frozen benchmark Table 1")
    parser.add_argument("--query-batch-frames", type=int, default=10, help="Measured frames queued before query readback")
    parser.add_argument("--warmup-frames", type=int, default=30)
    parser.add_argument("--frames-per-batch", type=int, default=100)
    args = parser.parse_args()

    if args.query_batch_frames <= 0 or args.warmup_frames < 0 or args.frames_per_batch <= 0:
        parser.error("query batch and measured frames must be positive; warmup must be non-negative")

    if args.skip_live:
        print("=" * 80)
        print("TABLE 1: ARCHIVED 4K GPU LATENCY BENCHMARKS (NOT RE-MEASURED BY THE NEW TIMER)")
        print("These files predate per-pass queries and bounded readback; use them as historical records only.")
        print("=" * 80)
        dgpu_frozen = os.path.join(ROOT, "reproduction", "data", "benchmarks", "final_pipeline_timing.json")
        igpu_frozen = os.path.join(ROOT, "reproduction", "data", "benchmarks", "igpu_final_pipeline_timing.json")
        print_frozen_table1(dgpu_frozen, "Discrete GPU Platform (NVIDIA GeForce RTX 5070 Ti Laptop GPU)")
        print_frozen_table1(igpu_frozen, "Integrated GPU Platform (AMD Radeon Graphics)")
        print("=" * 80)
        return

    print("[Timing Benchmark] Initializing ModernGL...")
    ctx = moderngl.create_context(standalone=True)
    renderer = ctx.info['GL_RENDERER']
    vendor = ctx.info['GL_VENDOR']
    version = ctx.info['GL_VERSION']
    print(f"  GPU: {renderer} ({vendor}), GL: {version}")

    is_igpu = "AMD" in renderer or "Radeon" in renderer or "Intel" in renderer
    if args.output:
        target_out_json = args.output
    elif args.overwrite_frozen:
        target_out_json = os.path.join(ROOT, "reproduction", "data", "benchmarks", "igpu_final_pipeline_timing.json") if is_igpu else OUT_JSON
    else:
        target_out_json = os.path.join(ROOT, "reproduction", "data", "benchmarks", "igpu_live_pipeline_timing.json" if is_igpu else "live_pipeline_timing.json")

    w_s, h_s = 320, 240
    w_p0, h_p0 = 640, 960
    w_out, h_out = 3840, 2160

    quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype='f4')
    vbo = ctx.buffer(quad)

    # Textures & FBOs
    dummy_input = np.full((h_s, w_s, 4), 128, dtype=np.uint8)
    in_tex = ctx.texture((w_s, h_s), 4, dummy_input.tobytes())
    p0_tex = ctx.texture((w_p0, h_p0), 4, dtype='f2')
    p0_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    fbo_p0 = ctx.framebuffer(color_attachments=[p0_tex])

    out_tex = ctx.texture((w_out, h_out), 4, dtype='f1')
    fbo_out = ctx.framebuffer(color_attachments=[out_tex])

    variants = {
        "Variant_A_Neural_16bit": {
            "name": "Ours Neural 16-bit (High Precision)",
            "slang_file": "crt-neural-downsample-pass0-16bit.slang",
            "weights_file": "neural_weights_16bit.png",
            "pass1_file": "crt-neural-downsample-pass1-16bit.slang",
            "mod_type": "neural_16bit"
        },
        "Variant_B_Neural_8bit": {
            "name": "Ours Neural 8-bit (Quantized Legacy)",
            "slang_file": "crt-neural-downsample-pass0.slang",
            "weights_file": "neural_weights.png",
            "pass1_file": "crt-neural-downsample-pass1.slang",
            "mod_type": "neural_8bit"
        },
        "Variant_C_Hierarchical": {
            "name": "Hierarchical Empirical Closed-Form (13 Parameters)",
            "slang_file": "crt-hierarchical-downsample-pass0.slang",
            "weights_file": None,
            "pass1_file": "crt-hierarchical-downsample-pass1.slang",
            "mod_type": "hierarchical"
        },
        "Variant_D_Fixed_Gain": {
            "name": "Fixed Gain Baseline (Gain=1.0)",
            "slang_file": "crt-analytical-downsample-pass0.slang",
            "weights_file": None,
            "pass1_file": "crt-analytical-downsample-pass1.slang",
            "mod_type": "fixed_gain"
        }
    }

    warmup_frames = args.warmup_frames
    batch_count = 3
    frames_per_batch = args.frames_per_batch
    total_measured_frames = batch_count * frames_per_batch

    results = {
        "metadata": {
            "protocol": f"{total_measured_frames} paired frame samples, each formed by summing independent Pass 0 and Pass 1 GPU timer queries",
            "quality_evidence_link": "Frozen current implementation assets and independent test evidence.",
            "frozen_asset_sha256": {
                "shaders/crt-neural-downsample-pass0-16bit.slang": sha256_file(os.path.join(SHADER_DIR, "crt-neural-downsample-pass0-16bit.slang")),
                "shaders/crt-neural-downsample-pass0.slang": sha256_file(os.path.join(SHADER_DIR, "crt-neural-downsample-pass0.slang")),
                "shaders/crt-hierarchical-downsample-pass0.slang": sha256_file(os.path.join(SHADER_DIR, "crt-hierarchical-downsample-pass0.slang")),
                "shaders/crt-analytical-downsample-pass0.slang": sha256_file(os.path.join(SHADER_DIR, "crt-analytical-downsample-pass0.slang")),
                "shaders/crt-neural-downsample-pass1.slang": sha256_file(os.path.join(SHADER_DIR, "crt-neural-downsample-pass1.slang")),
                "shaders/neural_weights_16bit.png": sha256_file(os.path.join(SHADER_DIR, "neural_weights_16bit.png")),
                "shaders/neural_weights.png": sha256_file(os.path.join(SHADER_DIR, "neural_weights.png")),
            },
            "runner_sha256": sha256_file(__file__),
            "gpu_hardware": renderer,
            "vendor": vendor,
            "gl_version": version,
            "viewport_resolution": [w_out, h_out],
            "intermediate_resolution": [w_p0, h_p0],
            "warmup_frames": warmup_frames,
            "batch_count": batch_count,
            "frames_per_batch": frames_per_batch,
            "total_measured_frames": total_measured_frames,
            "query_type": "one GL_TIME_ELAPSED query per pass draw",
            "measurement_sessions": "Pass 0 and Pass 1 are measured in order for each frame; their same-frame query results are summed",
            "query_batch_frames": args.query_batch_frames,
            "query_batch_count": (total_measured_frames + args.query_batch_frames - 1) // args.query_batch_frames,
            "batch_semantics": f"Query results are read after each bounded group of measured frames; reporting batches use {frames_per_batch} frames"
        },
        "variants": {}
    }

    for v_key, v_info in variants.items():
        print(f"\n[Timing] Benchmarking {v_key} ({v_info['name']})...")
        slang_path = os.path.join(SHADER_DIR, v_info["slang_file"])
        slang_src = open(slang_path, "r", encoding="utf-8").read()
        if v_info["mod_type"] == "fixed_gain":
            slang_src = replace_shader_marker(slang_src,
                r"^\s*float dyn_gain = 0\.35 \+ 0\.65 \* clamp\(distilled, 0\.0, 1\.0\);$",
                "    float dyn_gain = 1.0;",
                variant=v_key, marker="dynamic gain")

        prog0 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass0(slang_src))
        vao0 = ctx.vertex_array(prog0, [(vbo, '2f', 'in_pos')])
        tex_weights = None
        if v_info["weights_file"]:
            w_img = Image.open(os.path.join(SHADER_DIR, v_info["weights_file"])).convert("RGBA")
            tex_weights = ctx.texture(w_img.size, 4, w_img.tobytes())

        pass1_src = open(os.path.join(SHADER_DIR, v_info["pass1_file"]), "r", encoding="utf-8").read()
        prog1 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass1(pass1_src))
        vao1 = ctx.vertex_array(prog1, [(vbo, '2f', 'in_pos')])
        safe_set(prog1, 'Source', 0)
        safe_set(prog1, 'BRIGHTNESS', 1.00)
        safe_set(prog1, 'BACKLIGHT_MATCH', 0.00)
        safe_set(prog1, 'MASK_BLOOM', 0.70)
        safe_set(prog1, 'HALATION', 0.005)
        safe_set(prog1, 'MICRO_GLOW', 0.28)
        safe_set(prog1, 'SUBPIXEL_CROSSTALK', 0.00)
        safe_set(prog1, 'EXPOSURE', 1.00)
        safe_set(prog1, 'GAMMA_OUT', 2.20)
        safe_set(prog1, 'VIEW_DISTANCE_M', 2.00)
        safe_set(prog1, 'SCREEN_WIDTH_M', 0.589)
        safe_set(prog1, 'SourceSize', (float(w_p0), float(h_p0), 1.0 / w_p0, 1.0 / h_p0))
        safe_set(prog1, 'OriginalSize', (float(w_s), float(h_s), 1.0 / w_s, 1.0 / h_s))
        safe_set(prog1, 'OutputSize', (float(w_out), float(h_out), 1.0 / w_out, 1.0 / h_out))

        setup_uniforms_pass0(prog0, w_s, h_s)

        # Measure the complete two-pass pipeline with independent pass queries.
        print(f"  Measuring both passes ({total_measured_frames} frames; resolve every {args.query_batch_frames})...")

        def render_frame(_frame_index, measure_draw):
            fbo_p0.use()
            in_tex.use(0)
            if tex_weights:
                tex_weights.use(1)

            def draw_pass0():
                vao0.render(moderngl.TRIANGLE_STRIP)

            if measure_draw is None:
                draw_pass0()
            else:
                measure_draw(0, draw_pass0)

            fbo_out.use()
            p0_tex.use(0)

            def draw_pass1():
                vao1.render(moderngl.TRIANGLE_STRIP)

            if measure_draw is None:
                draw_pass1()
            else:
                measure_draw(1, draw_pass1)

        measurement = measure_pass_pipeline(
            ctx,
            render_frame,
            ["pass0", "pass1"],
            warmup_frames=warmup_frames,
            measured_frames=total_measured_frames,
            query_batch_frames=args.query_batch_frames,
        )
        total_times_ms = measurement["pipeline_total_ms"]
        pass0_times_ms = measurement["per_pass_ms"]["pass0"]
        pass1_times_ms = measurement["per_pass_ms"]["pass1"]
        stats_total = compute_stats(total_times_ms, batch_count, frames_per_batch)
        stats_pass0 = compute_stats(pass0_times_ms, batch_count, frames_per_batch)
        stats_pass1 = compute_stats(pass1_times_ms, batch_count, frames_per_batch)

        print(f"  -> Total: Mean={stats_total['mean_ms']:.4f} ms, Median={stats_total['median_ms']:.4f} ms, P95={stats_total['p95_ms']:.4f} ms")
        print(f"  -> Pass0: Mean={stats_pass0['mean_ms']:.4f} ms | Pass1: Mean={stats_pass1['mean_ms']:.4f} ms")

        results["variants"][v_key] = {
            "name": v_info["name"],
            "statistics": {
                "gpu_pipeline_total": stats_total,
                "gpu_pass0": stats_pass0,
                "gpu_pass1": stats_pass1
            },
            "raw_measurements": {
                "pipeline_total_ms": total_times_ms,
                "pass0_ms": pass0_times_ms,
                "pass1_ms": pass1_times_ms
            },
            "measurement_status": "valid",
            "query_batch_frames": measurement["query_batch_frames"],
            "query_batch_count": measurement["query_batch_count"]
        }

    with open(target_out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Timing Benchmark] Saved to {target_out_json}")

    print("\n" + "="*80)
    print(f"{'Variant':<25} | {'Total Mean (ms)':<15} | {'Median (ms)':<12} | {'P95 (ms)':<10} | {'Pass0 Mean (ms)':<15}")
    print("-"*80)
    for v_key, v_data in results["variants"].items():
        st = v_data["statistics"]["gpu_pipeline_total"]
        sp = v_data["statistics"].get("gpu_pass0", v_data["statistics"].get("gpu_pass0_diagnostic"))
        print(f"{v_key:<25} | {st['mean_ms']:.4f} ± {st['std_ms']:.4f} | {st['median_ms']:.4f}      | {st['p95_ms']:.4f}     | {sp['mean_ms']:.4f}")
    print("="*80)

if __name__ == "__main__":
    main()
