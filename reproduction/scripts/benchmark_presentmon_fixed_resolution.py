"""Compare RetroArch/Vulkan shader GPU activity at one fixed viewport."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

try:
    from .benchmark_retroarch_vulkan import (
        PRESENTMON_DEFAULT,
        SHADERS,
        _is_elevated,
        benchmark_shader,
        summarize_frame_times,
    )
except ImportError:  # Direct execution from the paper's reproduction commands.
    from benchmark_retroarch_vulkan import (
        PRESENTMON_DEFAULT,
        SHADERS,
        _is_elevated,
        benchmark_shader,
        summarize_frame_times,
    )


ROOT = Path(__file__).resolve().parents[2]


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        width_text, height_text = value.lower().split("x", 1)
        width, height = int(width_text), int(height_text)
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError("resolution must be WIDTHxHEIGHT, e.g. 2564x1540") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("resolution dimensions must be positive")
    return width, height


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=parse_resolution, default=(2564, 1540))
    parser.add_argument("--warmup-frames", type=int, default=300)
    parser.add_argument("--frames", type=int, default=1200)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--only", action="append", choices=list(SHADERS))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reproduction" / "data" / "benchmarks" / "retroarch_presentmon_fixed_resolution.json",
    )
    args = parser.parse_args()
    if args.warmup_frames < 0 or args.frames <= 0 or args.repeats <= 0:
        parser.error("warmup frames must be non-negative; measured frames and repeats must be positive")
    if not _is_elevated():
        parser.error("PresentMon ETW capture requires an elevated process")

    width, height = args.resolution
    selected = list(SHADERS if not args.only else dict.fromkeys(args.only))
    # Forward then reverse ordering balances gradual thermal and clock drift.
    order = selected + list(reversed(selected)) if args.repeats == 2 else [
        selected[i % len(selected)] for i in range(args.repeats * len(selected))
    ]
    grouped: dict[str, list[dict]] = {name: [] for name in selected}
    print(
        f"RetroArch/Vulkan, {width}x{height}, {args.warmup_frames} warmup + "
        f"{args.frames} measured frames, {args.repeats} repeats per shader."
    )
    print("Primary metric: PresentMon msGPUActive; this is not displayed gameplay FPS.")

    for index, name in enumerate(order, 1):
        print(f"[{index}/{len(order)}] {name}", flush=True)
        result = benchmark_shader(
            name,
            SHADERS[name],
            width,
            height,
            PRESENTMON_DEFAULT,
            frames=args.frames,
            warmup_frames=args.warmup_frames,
            sessions=1,
        )
        grouped[name].append(result)
        if result.get("measurement_status") != "valid":
            print(f"INVALID: {result.get('invalid_reason') or result.get('invalid_reasons')}", flush=True)
        else:
            print(
                f"GPU active {result['frametime_ms']:.4f} ms; "
                f"Present interval {result['host_present_interval_ms']:.4f} ms; "
                f"n={result['sample_count']}",
                flush=True,
            )

    measurements = {}
    for name, runs in grouped.items():
        valid = [run for run in runs if run.get("measurement_status") == "valid"]
        gpu_samples = [sample for run in valid for session in run["sessions"] for sample in session["raw_gpu_active_ms"]]
        present_samples = [sample for run in valid for session in run["sessions"] for sample in session["raw_present_intervals_ms"]]
        measurements[name] = {
            "measurement_status": "valid" if len(valid) == args.repeats else "incomplete_or_invalid",
            "run_gpu_active_mean_ms": [run.get("frametime_ms") for run in runs],
            "run_present_interval_mean_ms": [run.get("host_present_interval_ms") for run in runs],
            "runs": runs,
        }
        if gpu_samples:
            measurements[name]["gpu_active_statistics"] = summarize_frame_times(gpu_samples)
            measurements[name]["present_interval_statistics"] = summarize_frame_times(present_samples)

    payload = {
        "schema": "crt-imitate.retroarch-vulkan-fixed-resolution-presentmon.v1",
        "created_at": datetime.now().astimezone().isoformat(),
        "runner": str(Path(__file__).resolve().relative_to(ROOT)),
        "gpu_requested": "RetroArch-selected GPU; verify each returned session record",
        "resolution_requested": [width, height],
        "protocol": {
            "backend": "RetroArch Vulkan",
            "primary_metric": "PresentMon msGPUActive",
            "separate_context_metric": "PresentMon msBetweenPresents",
            "warmup_frames_discarded": args.warmup_frames,
            "measured_frames_per_run": args.frames,
            "repeats_per_shader": args.repeats,
            "run_order": order,
            "capture_guard_frames": 300,
            "interpretation": "GPU-active duration is per-frame work for the RetroArch process, not an isolated shader invocation or displayed gameplay frame rate.",
        },
        "measurements": measurements,
        "status": "complete" if all(item["measurement_status"] == "valid" for item in measurements.values()) else "completed_with_invalid_runs",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved benchmark record: {args.output}")
    return 0 if payload["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
