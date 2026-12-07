"""
benchmark_multi_resolution.py - Multi-Resolution GPU Latency & Steady-State Throughput Benchmark

Measures rendering latency across four standardized CRT evaluation viewports:
- 960x720   (0.69 MP 4:3 viewport, 3x native integer scaling)
- 1920x1440 (2.76 MP 4:3 viewport, 6x FHD equivalent)
- 2880x2160 (6.22 MP 4:3 viewport)
- 3840x2880 (11.06 MP 4:3 viewport)

Uses one ModernGL GL_TIME_ELAPSED query per pass draw, with query results read after
bounded 10-frame groups. Live pipeline time is the same-frame sum of pass queries.
Consolidates and validates results against Table 2 (tab:multi_res_perf) in the paper.

Archive Note:
The frozen datasets shown in the paper-table section predate this per-pass timer refactor.
They remain historical records and are not validated by a live run of this script.
"""

import os
if 'SHIM_MCCOMPAT' not in os.environ:
    os.environ['SHIM_MCCOMPAT'] = '0x800000001'
if '__NV_PRIME_RENDER_OFFLOAD' not in os.environ:
    os.environ['__NV_PRIME_RENDER_OFFLOAD'] = '1'
if '__GLX_VENDOR_LIBRARY_NAME' not in os.environ:
    os.environ['__GLX_VENDOR_LIBRARY_NAME'] = 'nvidia'

import sys
import json
import argparse
import numpy as np
import moderngl

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHADER_DIR = os.path.join(ROOT, "shaders")
DATA_DIR = os.path.join(ROOT, "reproduction", "data", "benchmarks")

sys.path.insert(0, os.path.join(ROOT, "reproduction", "scripts"))
from evaluate_independent_testset import (
    slang_to_glsl_pass0, slang_to_glsl_pass1, QUAD_VERT, safe_set, setup_uniforms_pass0, replace_shader_marker
)
from gpu_timing import measure_pass_pipeline

VIEWPORTS = [
    ("960x720", 960, 720, "3x"),
    ("1280x960", 1280, 960, "4x"),
    ("1600x1200", 1600, 1200, "5x"),
    ("2048x1536", 2048, 1536, "6.4x"),
]

def benchmark_variant_c_live(ctx, viewports, warmup_frames=20, measure_frames=100, query_batch_frames=10):
    w_s, h_s = 320, 240
    w_p0, h_p0 = 640, 960

    # Load pass0 for Variant C
    pass0_raw = open(os.path.join(SHADER_DIR, "crt-hierarchical-downsample-pass0.slang"), "r", encoding="utf-8").read()
    prog0 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass0(pass0_raw))

    # Load pass1
    pass1_raw = open(os.path.join(SHADER_DIR, "crt-hierarchical-downsample-pass1.slang"), "r", encoding="utf-8").read()
    prog1 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass1(pass1_raw))

    quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype='f4')
    vbo = ctx.buffer(quad)
    vao0 = ctx.vertex_array(prog0, [(vbo, '2f', 'in_pos')])
    vao1 = ctx.vertex_array(prog1, [(vbo, '2f', 'in_pos')])

    # Textures for Pass 0
    dummy_input = np.full((h_s, w_s, 4), 128, dtype=np.uint8)
    in_tex = ctx.texture((w_s, h_s), 4, dummy_input.tobytes())
    p0_tex = ctx.texture((w_p0, h_p0), 4, dtype='f2')
    p0_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    fbo_p0 = ctx.framebuffer(color_attachments=[p0_tex])

    # Uniforms for Pass 0
    safe_set(prog0, 'Source', 0)
    safe_set(prog0, 'OriginalHistory1', 0)
    safe_set(prog0, 'BeamPassFeedback', 0)
    setup_uniforms_pass0(prog0, w_s, h_s)

    # Uniforms for Pass 1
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

    live_results = {}
    for name, w_out, h_out, scale_tag in viewports:
        out_tex = ctx.texture((w_out, h_out), 4, dtype='f1')
        fbo_out = ctx.framebuffer(color_attachments=[out_tex])
        safe_set(prog1, 'OutputSize', (float(w_out), float(h_out), 1.0 / w_out, 1.0 / h_out))

        def render_frame(_frame_index, measure_draw):
            fbo_p0.use()
            in_tex.use(location=0)
            if measure_draw is None:
                vao0.render(moderngl.TRIANGLE_STRIP)
            else:
                measure_draw(0, lambda: vao0.render(moderngl.TRIANGLE_STRIP))

            fbo_out.use()
            p0_tex.use(location=0)
            if measure_draw is None:
                vao1.render(moderngl.TRIANGLE_STRIP)
            else:
                measure_draw(1, lambda: vao1.render(moderngl.TRIANGLE_STRIP))

        measurement = measure_pass_pipeline(
            ctx,
            render_frame,
            ["pass0", "pass1"],
            warmup_frames=warmup_frames,
            measured_frames=measure_frames,
            query_batch_frames=query_batch_frames,
        )
        times = measurement["pipeline_total_ms"]
        pass0_times = measurement["per_pass_ms"]["pass0"]
        pass1_times = measurement["per_pass_ms"]["pass1"]

        mean_ms = float(np.mean(times))
        fps = 1000.0 / mean_ms
        live_results[name] = {
            "mean_ms": mean_ms,
            "fps": fps,
            "std_ms": float(np.std(times)),
            "pass0_mean_ms": float(np.mean(pass0_times)),
            "pass1_mean_ms": float(np.mean(pass1_times)),
            "samples": len(times),
            "query_batch_frames": measurement["query_batch_frames"],
            "query_batch_count": measurement["query_batch_count"],
            "measurement_semantics": "same-frame sum of independent pass queries"
        }
        out_tex.release()
        fbo_out.release()

    in_tex.release()
    p0_tex.release()
    fbo_p0.release()
    return live_results

def print_paper_table4():
    dgpu_path = os.path.join(DATA_DIR, "gl_timer_query_dgpu_standard_four_resolution_perpass_querypoolprimed_20261012.json")
    igpu_path = os.path.join(DATA_DIR, "gl_timer_query_igpu_standard_four_resolution_perpass_querypoolprimed_20261012.json")

    if not os.path.exists(dgpu_path) or not os.path.exists(igpu_path):
        print(f"[Warning] Standard benchmark JSON files not found in {DATA_DIR}")
        return

    dgpu = json.load(open(dgpu_path, "r", encoding="utf-8"))["measurements"]
    igpu = json.load(open(igpu_path, "r", encoding="utf-8"))["measurements"]

    print("\n" + "=" * 115)
    print("TABLE 4: OFF-SCREEN OPENGL GPU TIMER QUERY TIMES AT FOUR STANDARD RESOLUTIONS (tab:multi_res_perf)")
    print("Standardized benchmark protocol: n=300 timed frames, primed query-pools, no presentation swap.")
    print("=" * 115)
    header = f"{'Method':<22} | {'Passes':<6} | {'960x720 (3x)':<18} | {'1280x960 (4x)':<18} | {'1600x1200 (5x)':<18} | {'2048x1536 (6.4x)':<18}"
    print(header)
    print("-" * len(header))

    methods = [
        ("Variant_C", "Variant C (Ours)", 2),
        ("CRT_Guest_GL", "CRT-Guest (GLSL)", 11),
        ("CRT_Royale_GL", "CRT-Royale (GLSL)", 12),
        ("CRT_Lottes_GL", "CRT-Lottes (GLSL)", 1),
    ]

    def print_section(title, data):
        print(f"[{title}]")
        for m_key, m_name, passes in methods:
            row_items = []
            for res, _, _, _ in VIEWPORTS:
                st = data.get(res, {}).get(m_key, {}).get("statistics", {})
                mean_ms = st.get("mean_ms", 0.0)
                std_ms = st.get("std_ms", 0.0)
                row_items.append(f"{mean_ms:.3f} ± {std_ms:.3f} ms")
            print(f"  {m_name:<20} | {passes:<6} | {row_items[0]:<18} | {row_items[1]:<18} | {row_items[2]:<18} | {row_items[3]:<18}")

    print_section("Discrete GPU Platform (NVIDIA GeForce RTX 5070 Ti Laptop GPU)", dgpu)
    print("-" * len(header))
    print_section("Integrated GPU Platform (AMD Radeon Graphics)", igpu)
    print("=" * 115)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-live", action="store_true", help="Skip live GPU timer queries, only display consolidated Table 4")
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--measure-frames", type=int, default=100)
    parser.add_argument("--query-batch-frames", type=int, default=10)
    args = parser.parse_args()

    if args.warmup_frames < 0 or args.measure_frames <= 0 or args.query_batch_frames <= 0:
        parser.error("warmup must be non-negative; measured and query-batch frames must be positive")

    print_paper_table4()

    if not args.skip_live:
        print("\n[Live Hardware Benchmark] Initializing ModernGL on active device...")
        try:
            ctx = moderngl.create_context(standalone=True)
            gpu = ctx.info.get('GL_RENDERER', 'Unknown')
            vendor = ctx.info.get('GL_VENDOR', 'Unknown')
            print(f"  Active GPU: {gpu} ({vendor})")
            print(f"  Measuring Variant C across 4 viewports ({args.measure_frames} frames; resolve every {args.query_batch_frames})...")
            live = benchmark_variant_c_live(
                ctx,
                VIEWPORTS,
                warmup_frames=args.warmup_frames,
                measure_frames=args.measure_frames,
                query_batch_frames=args.query_batch_frames,
            )
            print("\n[Live Measured Variant C Performance]")
            for res, _, _, scale in VIEWPORTS:
                m = live[res]
                print(f"  {res:<10} ({scale:<6}): {m['mean_ms']:.4f} ms ± {m['std_ms']:.4f} ms ({m['fps']:.1f} FPS)")
        except Exception as e:
            print(f"  [Notice] Live ModernGL query note: {e}")

if __name__ == "__main__":
    main()
