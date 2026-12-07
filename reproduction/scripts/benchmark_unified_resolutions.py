"""
benchmark_unified_resolutions.py - Rigorous Multi-Resolution GPU Latency & Steady-State Throughput Benchmark

Measures Variant C across standardized CRT evaluation viewports using native GL_TIME_ELAPSED queries:
- 960x720   (0.69 MP, 3x integer scaling)
- 1920x1440 (2.76 MP, 6x FHD equivalent)
- 2880x2160 (6.22 MP, 4:3 4K)
- 3840x2160 (8.29 MP, 16:9 UHD 4K, cross-validates Table 1)
- 3840x2880 (11.06 MP, 4:3 5K)

Protocol:
- 30 hardware warmup frames per resolution
- 300 measured frames (3 batches of 100 frames)
- One GL_TIME_ELAPSED query per pass draw; query results are resolved every 10 frames
- Reports per-pass timing and per-frame sum of pass timings; presentation is not included
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import moderngl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'reproduction' / 'scripts'))
from evaluate_independent_testset import (
    slang_to_glsl_pass0, slang_to_glsl_pass1, QUAD_VERT, safe_set, setup_uniforms_pass0
)
from gpu_timing import measure_pass_pipeline

VIEWPORTS = [
    ('960x720', 960, 720, 0.69, "3x"),
    ('1920x1440', 1920, 1440, 2.76, "6x"),
    ('2880x2160', 2880, 2160, 6.22, "4:3 4K"),
    ('3840x2160', 3840, 2160, 8.29, "16:9 4K UHD"),
    ('3840x2880', 3840, 2880, 11.06, "4:3 5K"),
]

def configure_device(target_device):
    if target_device == 'dgpu':
        os.environ['SHIM_MCCOMPAT'] = '0x800000001'
        os.environ['__NV_PRIME_RENDER_OFFLOAD'] = '1'
        os.environ['__GLX_VENDOR_LIBRARY_NAME'] = 'nvidia'
    elif target_device == 'igpu':
        if 'SHIM_MCCOMPAT' in os.environ:
            del os.environ['SHIM_MCCOMPAT']
        if '__NV_PRIME_RENDER_OFFLOAD' in os.environ:
            del os.environ['__NV_PRIME_RENDER_OFFLOAD']
        if '__GLX_VENDOR_LIBRARY_NAME' in os.environ:
            del os.environ['__GLX_VENDOR_LIBRARY_NAME']

def run_benchmark(device='dgpu', warmup_frames=30, batch_count=3, frames_per_batch=100, query_batch_frames=10, output_path=None):
    if warmup_frames < 0 or batch_count <= 0 or frames_per_batch <= 0 or query_batch_frames <= 0:
        raise ValueError("warmup must be non-negative; batch, measured-frame, and query-batch counts must be positive")
    configure_device(device)
    ctx = moderngl.create_context(standalone=True)
    renderer = ctx.info.get('GL_RENDERER', 'Unknown')
    vendor = ctx.info.get('GL_VENDOR', 'Unknown')
    version = ctx.info.get('GL_VERSION', 'Unknown')

    is_igpu = ("AMD" in renderer or "Radeon" in renderer or "Intel" in renderer) and ("NVIDIA" not in renderer)
    dev_label = "iGPU" if is_igpu else "dGPU"

    print("=" * 105)
    print(f"[{dev_label} Multi-Resolution Benchmark] Active Renderer: {renderer}")
    print(f"Vendor: {vendor} | OpenGL: {version}")
    print(f"Protocol: {warmup_frames} warmup frames, {batch_count}x{frames_per_batch} measured frames; separate pass queries resolve every {query_batch_frames} frames")
    print("=" * 105)

    w_s, h_s = 320, 240
    w_p0, h_p0 = 640, 960

    pass0_raw = (ROOT / 'shaders' / 'crt-hierarchical-downsample-pass0.slang').read_text(encoding='utf-8')
    prog0 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass0(pass0_raw))
    pass1_raw = (ROOT / 'shaders' / 'crt-hierarchical-downsample-pass1.slang').read_text(encoding='utf-8')
    prog1 = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=slang_to_glsl_pass1(pass1_raw))

    quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype='f4')
    vbo = ctx.buffer(quad)
    vao0 = ctx.vertex_array(prog0, [(vbo, '2f', 'in_pos')])
    vao1 = ctx.vertex_array(prog1, [(vbo, '2f', 'in_pos')])

    dummy_input = np.full((h_s, w_s, 4), 128, dtype=np.uint8)
    in_tex = ctx.texture((w_s, h_s), 4, dummy_input.tobytes())
    p0_tex = ctx.texture((w_p0, h_p0), 4, dtype='f2')
    p0_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
    fbo_p0 = ctx.framebuffer(color_attachments=[p0_tex])

    safe_set(prog0, 'Source', 0)
    safe_set(prog0, 'OriginalHistory1', 0)
    safe_set(prog0, 'BeamPassFeedback', 0)
    setup_uniforms_pass0(prog0, w_s, h_s)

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

    total_measured_frames = batch_count * frames_per_batch
    results = {}
    table_rows = []

    for name, w_out, h_out, mp, desc in VIEWPORTS:
        out_tex = ctx.texture((w_out, h_out), 4, dtype='f1')
        fbo_out = ctx.framebuffer(color_attachments=[out_tex])
        safe_set(prog1, 'OutputSize', (float(w_out), float(h_out), 1.0 / w_out, 1.0 / h_out))

        def render_frame(_frame_index, measure_draw):
            fbo_p0.use()
            in_tex.use(0)
            if measure_draw is None:
                vao0.render(moderngl.TRIANGLE_STRIP)
            else:
                measure_draw(0, lambda: vao0.render(moderngl.TRIANGLE_STRIP))

            fbo_out.use()
            p0_tex.use(0)
            if measure_draw is None:
                vao1.render(moderngl.TRIANGLE_STRIP)
            else:
                measure_draw(1, lambda: vao1.render(moderngl.TRIANGLE_STRIP))

        measurement = measure_pass_pipeline(
            ctx,
            render_frame,
            ["pass0", "pass1"],
            warmup_frames=warmup_frames,
            measured_frames=total_measured_frames,
            query_batch_frames=query_batch_frames,
        )
        p0_times = measurement["per_pass_ms"]["pass0"]
        p1_times = measurement["per_pass_ms"]["pass1"]
        tot_times = measurement["pipeline_total_ms"]

        tot_arr = np.array(tot_times)
        batch_means = [float(np.mean(tot_arr[i * frames_per_batch:(i + 1) * frames_per_batch])) for i in range(batch_count)]
        batch_var = float(np.var(batch_means))

        m_p0 = float(np.mean(p0_times))
        m_p1 = float(np.mean(p1_times))
        m_tot = float(np.mean(tot_arr))
        std_tot = float(np.std(tot_arr))
        med_tot = float(np.median(tot_arr))
        p95_tot = float(np.percentile(tot_arr, 95))
        gpu_throughput_fps = float(1000.0 / max(m_tot, 1e-6))

        results[name] = {
            "measurement_status": "valid",
            "megapixels": mp,
            "description": desc,
            "pass0_mean_ms": m_p0,
            "pass1_mean_ms": m_p1,
            "total_mean_ms": m_tot,
            "total_std_ms": std_tot,
            "total_median_ms": med_tot,
            "total_p95_ms": p95_tot,
            "batch_means": batch_means,
            "batch_var": batch_var,
            "gpu_throughput_fps": gpu_throughput_fps,
            "sample_count": total_measured_frames,
            "query_batch_frames": measurement["query_batch_frames"],
            "query_batch_count": measurement["query_batch_count"],
            "total_measurement_semantics": "same-frame sum of independent Pass 0 and Pass 1 GPU timer queries"
        }

        table_rows.append({
            "name": name,
            "desc": desc,
            "mp": mp,
            "p0": m_p0,
            "p1": m_p1,
            "tot": m_tot,
            "std": std_tot,
            "med": med_tot,
            "p95": p95_tot,
            "gpu_throughput_fps": gpu_throughput_fps
        })

        out_tex.release()
        fbo_out.release()

    in_tex.release()
    p0_tex.release()
    fbo_p0.release()

    # Print clean summary table
    print("Total is the per-frame sum of the same run's independent Pass 0 and Pass 1 GPU query samples.")
    header = f"{'Viewport':<12} | {'MP':<6} | {'Pass 0 (ms)':<12} | {'Pass 1 (ms)':<12} | {'Total Mean (ms)':<16} | {'Median (ms)':<12} | {'P95 (ms)':<10} | {'Throughput':<12}"
    print(header)
    print("-" * len(header))
    for r in table_rows:
        tot_str = f"{r['tot']:.4f} ± {r['std']:.4f}"
        throughput_str = f"{r['gpu_throughput_fps']:.0f} GPU-eq FPS"
        print(f"{r['name']:<12} | {r['mp']:<6.2f} | {r['p0']:<12.4f} | {r['p1']:<12.4f} | {tot_str:<16} | {r['med']:<12.4f} | {r['p95']:<10.4f} | {throughput_str:<18}")
    print("=" * len(header))

    out_file = Path(output_path) if output_path else ROOT / "reproduction" / "data" / "benchmarks" / f"{'igpu' if is_igpu else 'dgpu'}_unified_multi_resolution_timings.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device_type": dev_label,
        "hardware": {
            "renderer": renderer,
            "vendor": vendor,
            "gl_version": version
        },
        "protocol": {
            "warmup_frames": warmup_frames,
            "batch_count": batch_count,
            "frames_per_batch": frames_per_batch,
            "total_measured_frames": total_measured_frames,
            "measurement_boundary": "isolated GPU fragment pipeline in ModernGL standalone context",
            "query_type": "one GL_TIME_ELAPSED query per pass draw",
            "measurement_semantics": "Pass 0 and Pass 1 query samples are paired by frame index; total is their sum",
            "query_batch_frames": query_batch_frames,
            "query_batch_count": (total_measured_frames + query_batch_frames - 1) // query_batch_frames,
            "batch_semantics": "Query results resolve after each bounded group; report batches are separate statistics only",
            "throughput_definition": "gpu_throughput_fps = 1000 / total_mean_ms; not display refresh rate"
        },
        "measurements": results
    }
    out_file.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    print(f"\n[Audit Record Saved] -> {out_file}\n")
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-resolution timing benchmark")
    parser.add_argument("--device", choices=['dgpu', 'igpu', 'auto'], default='dgpu', help="Target GPU device")
    parser.add_argument("--warmup", type=int, default=30, help="Warmup frames")
    parser.add_argument("--batches", type=int, default=3, help="Number of measurement batches")
    parser.add_argument("--frames-per-batch", type=int, default=100, help="Frames per batch")
    parser.add_argument("--query-batch-frames", type=int, default=10, help="Measured frames queued before GPU query readback")
    parser.add_argument("--output", type=Path, help="Optional JSON output path; defaults to the device's standard benchmark file")
    args = parser.parse_args()

    run_benchmark(
        device=args.device,
        warmup_frames=args.warmup,
        batch_count=args.batches,
        frames_per_batch=args.frames_per_batch,
        query_batch_frames=args.query_batch_frames,
        output_path=args.output
    )
