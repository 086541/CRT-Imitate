"""Measure steady-state RetroArch/Vulkan per-frame GPU activity with PresentMon.

The primary metric is msGPUActive for each presented frame. Host-side
msBetweenPresents intervals are recorded separately. Neither metric is an
isolated shader-only timer or a measure of displayed gameplay FPS.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import ctypes
import hashlib
import json
import math
import re
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RA_DIR = Path(r"C:\RetroArch-Win64")
RA_EXE = RA_DIR / "retroarch.exe"
CORE = RA_DIR / "cores" / "anarch_libretro.dll"
PRESENTMON_DEFAULT = (
    ROOT
    / "reproduction"
    / "data"
    / "benchmarks"
    / "retroarch_vulkan_igpu_presentmon_20261010"
    / "tools"
    / "PresentMon_2.6.0"
    / "PresentMon-2.6.0-x64.exe"
)
DEFAULT_OUTPUT = ROOT / "reproduction" / "data" / "benchmarks" / "retroarch_vulkan_presentmon_steady_state.json"

SHADERS = {
    "Variant_C": ROOT / "shaders" / "crt-hierarchical-downsampled.slangp",
    "CRT_Guest": RA_DIR / "shaders" / "shaders_slang" / "crt" / "crt-guest-advanced.slangp",
    "CRT_Royale": RA_DIR / "shaders" / "shaders_slang" / "crt" / "crt-royale.slangp",
    "CRT_Lottes": RA_DIR / "shaders" / "shaders_slang" / "crt" / "crt-lottes.slangp",
}

VIEWPORTS = [
    ("960x720", 960, 720, 0.69),
    ("1920x1440", 1920, 1440, 2.76),
    ("2880x2160", 2880, 2160, 6.22),
    ("3840x2160", 3840, 2160, 8.29),
    ("3840x2880", 3840, 2880, 11.06),
]

PRESENTMON_INTERVAL_COLUMN = "msBetweenPresents"
PRESENTMON_GPU_ACTIVE_COLUMN = "msGPUActive"
CAPTURE_TIMEOUT_SECONDS = 180
CAPTURE_STARTUP_GUARD_FRAMES = 300
# This no-content, VSync-off benchmark is uncapped. The value only sizes the
# PresentMon collection window; every run is still rejected unless the exact
# requested warmup and measured sample counts are present.
CAPTURE_RATE_ESTIMATE_FPS = 60


def _row_value(row: dict[str, str], column: str) -> str:
    for key, value in row.items():
        if key and key.strip().lstrip("\ufeff").casefold() == column.casefold():
            return (value or "").strip()
    return ""


def extract_presentmon_samples(csv_path: Path, process_id: int, warmup_frames: int, measured_frames: int):
    """Return post-warmup GPU-active times and host present intervals for the exact PID."""
    target_rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = [name.strip().lstrip("\ufeff").casefold() for name in (reader.fieldnames or []) if name]
        required_columns = {
            "application", "processid", "swapchainaddress", "runtime",
            PRESENTMON_INTERVAL_COLUMN.casefold(), PRESENTMON_GPU_ACTIVE_COLUMN.casefold(),
        }
        missing_columns = required_columns - set(fieldnames)
        if missing_columns:
            raise ValueError(f"PresentMon CSV is missing required columns: {sorted(missing_columns)}")
        for row in reader:
            pid_text = _row_value(row, "ProcessID")
            try:
                row_pid = int(float(pid_text))
            except (TypeError, ValueError):
                continue
            if row_pid != process_id:
                continue
            app = _row_value(row, "Application").lower()
            # PresentMon may resolve a short-lived PID as <unknown> after the
            # process exits. The exact PID filter above keeps those rows bound
            # to the RetroArch instance launched by this benchmark.
            if app and app not in {"retroarch.exe", "<unknown>"}:
                continue
            interval_text = _row_value(row, PRESENTMON_INTERVAL_COLUMN)
            gpu_active_text = _row_value(row, PRESENTMON_GPU_ACTIVE_COLUMN)
            try:
                interval_ms = float(interval_text)
            except (TypeError, ValueError):
                interval_ms = math.nan
            try:
                gpu_active_ms = float(gpu_active_text)
            except (TypeError, ValueError):
                gpu_active_ms = math.nan
            target_rows.append({
                "swapchain": _row_value(row, "SwapChainAddress"),
                "runtime": _row_value(row, "Runtime"),
                "application": app,
                "interval_ms": interval_ms,
                "gpu_active_ms": gpu_active_ms,
            })

    if not target_rows:
        raise ValueError(f"PresentMon captured no rows for RetroArch PID {process_id}")

    swapchain_counts = Counter(row["swapchain"] for row in target_rows)
    largest_count = max(swapchain_counts.values())
    primary_candidates = [address for address, count in swapchain_counts.items() if count == largest_count]
    vulkan_candidates = [
        address for address in primary_candidates
        if any(row["swapchain"] == address and "vulkan" in row["runtime"].lower() for row in target_rows)
    ]
    if len(vulkan_candidates) == 1:
        primary_swapchain = vulkan_candidates[0]
    elif len(primary_candidates) == 1:
        primary_swapchain = primary_candidates[0]
    else:
        raise ValueError(f"PresentMon found multiple equally frequent RetroArch swapchains: {primary_candidates}")
    primary_rows = [row for row in target_rows if row["swapchain"] == primary_swapchain]
    runtimes = sorted({row["runtime"] for row in primary_rows if row["runtime"]})
    required_rows = warmup_frames + measured_frames
    if len(primary_rows) < required_rows:
        raise ValueError(
            f"PresentMon captured {len(primary_rows)} rows for RetroArch PID {process_id}'s primary Vulkan swapchain; "
            f"need at least {required_rows} ({warmup_frames} warmup + {measured_frames} measured)"
        )
    measured_rows = primary_rows[warmup_frames:required_rows]
    selected_present_intervals = np.asarray([row["interval_ms"] for row in measured_rows], dtype=np.float64)
    selected_gpu_active = np.asarray([row["gpu_active_ms"] for row in measured_rows], dtype=np.float64)
    invalid_present_count = int(np.count_nonzero(~np.isfinite(selected_present_intervals) | (selected_present_intervals <= 0.0)))
    if invalid_present_count:
        raise ValueError(f"{invalid_present_count}/{measured_frames} measured present intervals are invalid")
    invalid_gpu_count = int(np.count_nonzero(~np.isfinite(selected_gpu_active) | (selected_gpu_active <= 0.0)))
    if invalid_gpu_count:
        raise ValueError(
            f"{invalid_gpu_count}/{measured_frames} measured {PRESENTMON_GPU_ACTIVE_COLUMN} samples are invalid"
        )
    return selected_gpu_active.tolist(), selected_present_intervals.tolist(), len(primary_rows), {
        "process_row_count": len(target_rows),
        "primary_swapchain": primary_swapchain,
        "runtime": runtimes,
        "application": sorted({row["application"] for row in primary_rows}),
        "gpu_active_column": PRESENTMON_GPU_ACTIVE_COLUMN,
    }


def summarize_frame_times(samples_ms: list[float]) -> dict:
    values = np.asarray(samples_ms, dtype=np.float64)
    if values.size == 0 or np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("Cannot summarize an empty or invalid frame-time sample set")
    mean_ms = float(np.mean(values))
    return {
        "sample_count": int(values.size),
        "mean_ms": mean_ms,
        "median_ms": float(np.median(values)),
        "std_ms": float(np.std(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
        "mean_fps_from_interval": 1000.0 / mean_ms,
    }


def _presentmon_command(
    presentmon_exe: Path,
    output_csv: Path,
    process_id: int,
    session_name: str,
    capture_seconds: int,
) -> list[str]:
    return [
        str(presentmon_exe),
        "--session_name", session_name,
        "--stop_existing_session",
        "--process_id", str(process_id),
        "--output_file", str(output_csv),
        "--v1_metrics",
        "--no_console_stats",
        "--no_track_input",
        "--set_circular_buffer_size", "1048576",
        "--timed", str(capture_seconds),
        "--terminate_after_timed",
    ]


def _is_elevated() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return False


def _read_log_text(path: Path) -> str:
    """Read Windows process logs that may use UTF-8 or UTF-16 encoding."""
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    if data.count(b"\x00") > len(data) // 5:
        return data.decode("utf-16-le", errors="replace")
    return data.decode("utf-8-sig", errors="replace")


def _shader_source_names(shader_path: Path) -> list[str]:
    """Read pass source basenames from a RetroArch shader preset."""
    text = shader_path.read_text(encoding="utf-8-sig", errors="replace")
    names = []
    for line in text.splitlines():
        match = re.match(r"^\s*shader\d+\s*=\s*(.*?)\s*$", line, re.IGNORECASE)
        if not match:
            continue
        value = match.group(1).split("#", 1)[0].strip().strip("\"'")
        if value:
            names.append(Path(value.replace("/", "\\")).name.casefold())
    return names


def _running_retroarch_pids() -> list[int]:
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq retroarch.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Could not verify that no other RetroArch instance is running: {exc}") from exc
    if result.returncode != 0:
        raise RuntimeError(f"tasklist failed with exit code {result.returncode}: {result.stderr.strip()}")
    pids = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) >= 2 and row[0].strip().casefold() == "retroarch.exe":
            try:
                pids.append(int(row[1]))
            except ValueError:
                continue
    return pids


def _capture_session(
    cmd: list[str],
    presentmon_exe: Path,
    run_dir: Path,
    name: str,
    warmup_frames: int,
    measured_frames: int,
    expected_resolution: tuple[int, int],
    expected_shader_sources: list[str],
):
    run_id = uuid.uuid4().hex[:12]
    session_name = f"CRT-Imitate-PresentMon-{run_id}"
    csv_path = run_dir / f"{name}_{run_id}_presentmon.csv"
    stderr_path = run_dir / f"{name}_{run_id}_presentmon_stderr.txt"
    retroarch_log = run_dir / f"{name}_{run_id}_retroarch.log"
    total_frames = warmup_frames + measured_frames + CAPTURE_STARTUP_GUARD_FRAMES
    # Terminate the ETW capture deterministically after enough time for the
    # requested presents, even if PresentMon misses the target process-exit
    # event. This is an uncapped no-content workload; eight extra seconds
    # cover startup and ETW attachment. The capture is invalidated if it does
    # not contain every requested sample, so this estimate cannot admit a
    # short capture as valid.
    capture_seconds = min(
        CAPTURE_TIMEOUT_SECONDS,
        max(15, math.ceil(total_frames / CAPTURE_RATE_ESTIMATE_FPS) + 8),
    )
    pm = None
    ra = None

    active_pids = _running_retroarch_pids()
    if active_pids:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"RetroArch is already running (PID(s) {active_pids}); close it to isolate the capture",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
        }

    with stderr_path.open("w", encoding="utf-8", errors="replace") as pm_stderr:
        try:
            # Launch RetroArch first so PresentMon can bind to its exact PID.
            # The extra tail frames compensate for the short ETW attach delay;
            # they are never included in the requested warmup or measured slice.
            ra = subprocess.Popen(
                [*cmd, f"--log-file={retroarch_log}", "-v"],
                cwd=str(RA_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            process_id = ra.pid
            pm = subprocess.Popen(
                _presentmon_command(
                    presentmon_exe, csv_path, process_id, session_name, capture_seconds,
                ),
                cwd=str(run_dir),
                stdout=pm_stderr,
                stderr=subprocess.STDOUT,
            )
            time.sleep(0.2)
            if pm.poll() is not None:
                pm_stderr.flush()
                pm_log_excerpt = _read_log_text(stderr_path)[-1200:]
                raise RuntimeError(
                    f"PresentMon exited during startup (exit code {pm.returncode}): {pm_log_excerpt.strip()}"
                )

            try:
                ra.wait(timeout=CAPTURE_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                ra.terminate()
                try:
                    ra.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    ra.kill()
                    ra.wait()
                raise TimeoutError(f"RetroArch exceeded {CAPTURE_TIMEOUT_SECONDS}s for {total_frames} frames")

            if ra.returncode != 0:
                raise RuntimeError(f"RetroArch exited with code {ra.returncode}")

            try:
                pm.wait(timeout=capture_seconds + 10)
            except subprocess.TimeoutExpired:
                pm.terminate()
                try:
                    pm.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pm.kill()
                    pm.wait()
                raise TimeoutError(
                    f"PresentMon did not finish its {capture_seconds}s timed capture"
                )

        except Exception as exc:
            if ra is not None and ra.poll() is None:
                ra.terminate()
                try:
                    ra.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    ra.kill()
                    ra.wait()
            if pm is not None and pm.poll() is None:
                pm.terminate()
                try:
                    pm.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pm.kill()
                    pm.wait()
            return {
                "measurement_status": "invalid",
                "invalid_reason": f"{type(exc).__name__}: {exc}",
                "presentmon_csv": str(csv_path),
                "presentmon_stderr": str(stderr_path),
                "retroarch_log": str(retroarch_log),
                "retroarch_pid": ra.pid if ra is not None else None,
            }

    stderr_text = _read_log_text(stderr_path)
    low_stderr = stderr_text.lower()
    retroarch_log_text = _read_log_text(retroarch_log)
    gpu_match = re.search(r'Using GPU: "([^"]+)"', retroarch_log_text)
    gpu_device = gpu_match.group(1) if gpu_match else None
    backend_match = re.search(r'\[Display\] Found display driver: "([^"]+)"', retroarch_log_text)
    renderer_backend = backend_match.group(1).lower() if backend_match else None
    resolution_match = re.search(r'Using resolution (\d+)x(\d+)', retroarch_log_text)
    compiled_sources = {
        Path(value.replace("/", "\\")).name.casefold()
        for value in re.findall(r'Compiling shader: "([^"]+)"', retroarch_log_text, re.IGNORECASE)
    }
    actual_resolution = (
        (int(resolution_match.group(1)), int(resolution_match.group(2)))
        if resolution_match else None
    )
    if "requires elevated privilege" in low_stderr or "access is denied" in low_stderr:
        return {
            "measurement_status": "invalid",
            "invalid_reason": "PresentMon lacks permission to capture process presents; run the benchmark elevated",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
            "retroarch_log": str(retroarch_log),
            "gpu_device": gpu_device,
            "renderer_backend": renderer_backend,
            "retroarch_pid": ra.pid if ra is not None else None,
        }
    lost_counts = [
        int(value)
        for value in re.findall(r"(\d+)\s+(?:etw\s+)?events?\s+(?:were\s+)?lost", low_stderr)
    ]
    if any(count > 0 for count in lost_counts):
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"PresentMon reported lost ETW events: {lost_counts}",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
            "retroarch_log": str(retroarch_log),
            "gpu_device": gpu_device,
            "renderer_backend": renderer_backend,
            "retroarch_pid": ra.pid if ra is not None else None,
        }
    if pm.returncode != 0:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"PresentMon exited with code {pm.returncode}",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
            "retroarch_log": str(retroarch_log),
            "gpu_device": gpu_device,
            "renderer_backend": renderer_backend,
            "retroarch_pid": ra.pid if ra is not None else None,
        }

    if not gpu_device or renderer_backend != "vulkan":
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"RetroArch log did not confirm Vulkan and its GPU (backend={renderer_backend}, gpu={gpu_device})",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
            "retroarch_log": str(retroarch_log),
            "gpu_device": gpu_device,
            "renderer_backend": renderer_backend,
            "retroarch_pid": ra.pid,
        }

    if actual_resolution != expected_resolution:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"RetroArch swapchain size {actual_resolution} does not match requested {expected_resolution}",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
            "retroarch_log": str(retroarch_log),
            "gpu_device": gpu_device,
            "renderer_backend": renderer_backend,
            "actual_resolution": actual_resolution,
            "retroarch_pid": ra.pid,
        }

    missing_shader_sources = [source for source in expected_shader_sources if source not in compiled_sources]
    if missing_shader_sources:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"RetroArch log did not confirm shader pass compilation: {missing_shader_sources}",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
            "retroarch_log": str(retroarch_log),
            "gpu_device": gpu_device,
            "renderer_backend": renderer_backend,
            "actual_resolution": actual_resolution,
            "expected_shader_sources": expected_shader_sources,
            "compiled_shader_sources": sorted(compiled_sources),
            "retroarch_pid": ra.pid,
        }

    try:
        gpu_active_samples, present_interval_samples, captured_rows, capture_details = extract_presentmon_samples(
            csv_path, ra.pid, warmup_frames, measured_frames
        )
    except Exception as exc:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"{type(exc).__name__}: {exc}",
            "presentmon_csv": str(csv_path),
            "presentmon_stderr": str(stderr_path),
            "retroarch_log": str(retroarch_log),
            "gpu_device": gpu_device,
            "renderer_backend": renderer_backend,
            "actual_resolution": actual_resolution,
            "retroarch_pid": ra.pid if ra is not None else None,
        }

    return {
        "measurement_status": "valid",
        "gpu_device": gpu_device,
        "renderer_backend": renderer_backend,
        "actual_resolution": actual_resolution,
        "presentmon_runtime": capture_details["runtime"],
        "loaded_shader_passes": sorted(set(expected_shader_sources)),
        "retroarch_pid": ra.pid,
        "captured_present_rows": captured_rows,
        **capture_details,
        "warmup_rows_discarded": warmup_frames,
        "measured_frame_count": len(gpu_active_samples),
        "frametime_source": f"PresentMon {PRESENTMON_GPU_ACTIVE_COLUMN} for the launched RetroArch PID",
        "presentmon_csv": str(csv_path),
        "presentmon_stderr": str(stderr_path),
        "retroarch_log": str(retroarch_log),
        "statistics": summarize_frame_times(gpu_active_samples),
        "present_interval_statistics": summarize_frame_times(present_interval_samples),
        "raw_gpu_active_ms": gpu_active_samples,
        "raw_present_intervals_ms": present_interval_samples,
    }


def benchmark_shader(
    name,
    shader_path,
    width,
    height,
    presentmon_exe,
    frames=1200,
    warmup_frames=300,
    sessions=2,
    gpu_index=0,
):
    if not _is_elevated():
        return {
            "measurement_status": "invalid",
            "invalid_reason": "PresentMon ETW capture requires an elevated benchmark process; no measurement was started",
            "frametime_ms": None,
            "fps": None,
            "sessions": [],
        }
    try:
        active_pids = _running_retroarch_pids()
    except Exception as exc:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"{type(exc).__name__}: {exc}",
            "frametime_ms": None,
            "fps": None,
            "sessions": [],
        }
    if active_pids:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"RetroArch is already running (PID(s) {active_pids}); close it to isolate the capture",
            "frametime_ms": None,
            "fps": None,
            "sessions": [],
        }

    run_dir = ROOT / "tmp" / "retroarch_presentmon_runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = ROOT / "tmp" / f"ra_bench_{width}x{height}.cfg"
    try:
        expected_shader_sources = _shader_source_names(Path(shader_path))
    except Exception as exc:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"Could not read shader preset passes: {type(exc).__name__}: {exc}",
            "frametime_ms": None,
            "fps": None,
            "sessions": [],
        }
    if not expected_shader_sources:
        return {
            "measurement_status": "invalid",
            "invalid_reason": f"Shader preset has no shader passes: {shader_path}",
            "frametime_ms": None,
            "fps": None,
            "sessions": [],
        }

    config_lines = [
        'config_save_on_exit = "false"',
        'video_driver = "vulkan"',
        f'vulkan_gpu_index = "{gpu_index}"',
        'video_vsync = "false"',
        'video_hard_sync = "false"',
        'video_frame_delay = "0"',
        'fastforward_ratio = "0.0"',
        'audio_enable = "false"',
        'video_fullscreen = "false"',
        'video_windowed_fullscreen = "false"',
        f'video_window_width = "{width}"',
        f'video_window_height = "{height}"',
        f'video_windowed_position_width = "{width}"',
        f'video_windowed_position_height = "{height}"',
        'video_windowed_position_x = "0"',
        'video_windowed_position_y = "0"',
        'fps_show = "false"',
        'menu_show_load_core = "false"',
        'pause_nonactive = "false"',
    ]
    cfg_file.write_text("\n".join(config_lines), encoding="utf-8")

    total_run_frames = warmup_frames + frames + CAPTURE_STARTUP_GUARD_FRAMES
    cmd = [
        str(RA_EXE),
        "-L", str(CORE),
        "-M", "noload-nosave",
        f"--appendconfig={cfg_file}",
        f"--set-shader={shader_path}",
        f"--max-frames={total_run_frames}",
    ]

    session_results = []
    for session_index in range(sessions):
        print(f"      PresentMon session {session_index + 1}/{sessions} ({total_run_frames} frames)...", flush=True)
        session = _capture_session(
            cmd,
            Path(presentmon_exe),
            run_dir,
            f"{name}_{width}x{height}_session{session_index + 1}",
            warmup_frames,
            frames,
            (width, height),
            expected_shader_sources,
        )
        session_results.append(session)

    invalid_sessions = [session for session in session_results if session["measurement_status"] != "valid"]
    if invalid_sessions:
        return {
            "measurement_status": "invalid",
            "invalid_reasons": [session.get("invalid_reason", "invalid PresentMon capture") for session in invalid_sessions],
            "frametime_ms": None,
            "fps": None,
            "total_frames_per_session": total_run_frames,
            "warmup_frames_discarded": warmup_frames,
            "measured_frames_per_session": frames,
            "capture_guard_frames": CAPTURE_STARTUP_GUARD_FRAMES,
            "sessions": session_results,
        }

    all_gpu_active_samples = [value for session in session_results for value in session["raw_gpu_active_ms"]]
    all_present_intervals = [value for session in session_results for value in session["raw_present_intervals_ms"]]
    summary = summarize_frame_times(all_gpu_active_samples)
    present_summary = summarize_frame_times(all_present_intervals)
    session_means = [session["statistics"]["mean_ms"] for session in session_results]
    return {
        "measurement_status": "valid",
        "frametime_source": f"PresentMon {PRESENTMON_GPU_ACTIVE_COLUMN}; per-frame GPU-active duration after warmup",
        "frametime_ms": summary["mean_ms"],
        "fps": summary["mean_fps_from_interval"],
        "gpu_active_rate_equivalent_fps": summary["mean_fps_from_interval"],
        "fps_basis": f"1000 / mean {PRESENTMON_GPU_ACTIVE_COLUMN}; this is not displayed FPS",
        "median_ms": summary["median_ms"],
        "p95_ms": summary["p95_ms"],
        "std_ms": summary["std_ms"],
        "repeats_ms": session_means,
        "host_present_interval_ms": present_summary["mean_ms"],
        "host_present_fps": present_summary["mean_fps_from_interval"],
        "host_present_interval_statistics": present_summary,
        "total_frames_per_session": total_run_frames,
        "warmup_frames_discarded": warmup_frames,
        "measured_frames_per_session": frames,
        "capture_guard_frames": CAPTURE_STARTUP_GUARD_FRAMES,
        "sample_count": len(all_gpu_active_samples),
        "sessions": session_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presentmon", type=Path, default=PRESENTMON_DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warmup-frames", type=int, default=300)
    parser.add_argument("--frames", type=int, default=1200)
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--only", action="append", choices=list(SHADERS))
    args = parser.parse_args()

    if args.warmup_frames < 0 or args.frames <= 0 or args.sessions <= 0:
        parser.error("warmup frames must be non-negative; measured frames and sessions must be positive")
    for path, label in ((RA_EXE, "RetroArch executable"), (CORE, "RetroArch core"), (args.presentmon, "PresentMon executable")):
        if not path.exists():
            parser.error(f"{label} not found: {path}")
    selected_shaders = {name: path for name, path in SHADERS.items() if not args.only or name in args.only}
    for name, path in selected_shaders.items():
        if not path.exists():
            parser.error(f"Shader preset not found for {name}: {path}")

    print("RETROARCH/VULKAN STEADY-STATE FRAME PRESENT BENCHMARK")
    print(f"RetroArch: {RA_EXE}")
    print(f"PresentMon: {args.presentmon}")
    print(f"Protocol: discard {args.warmup_frames} captured presents, measure next {args.frames}; allow {CAPTURE_STARTUP_GUARD_FRAMES} extra frames for ETW attach")
    print(f"Primary metric: PresentMon {PRESENTMON_GPU_ACTIVE_COLUMN} (per-frame GPU-active duration)")

    results = {}
    for res_name, width, height, mp in VIEWPORTS:
        print(f"\n>>> {res_name} ({mp:.2f} MP) <<<")
        results[res_name] = {}
        for shader_name, shader_path in selected_shaders.items():
            print(f"  {shader_name:<15} ...", flush=True)
            result = benchmark_shader(
                shader_name,
                shader_path,
                width,
                height,
                args.presentmon,
                frames=args.frames,
                warmup_frames=args.warmup_frames,
                sessions=args.sessions,
            )
            result["megapixels"] = mp
            results[res_name][shader_name] = result
            if result["measurement_status"] == "valid":
                print(
                    f"    {result['frametime_ms']:.4f} ms GPU-active | "
                    f"{result['fps']:.1f} GPU-rate-equivalent FPS | "
                    f"{result['host_present_fps']:.1f} host-present FPS"
                )
            else:
                reasons = "; ".join(result.get("invalid_reasons", [result.get("invalid_reason", "invalid capture")]))
                print(f"    INVALID — {reasons}")

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runner_path": str(Path(__file__).resolve()),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "presentmon_executable": str(args.presentmon.resolve()),
        "protocol": {
            "renderer": "RetroArch Vulkan",
            "metric": PRESENTMON_GPU_ACTIVE_COLUMN,
            "measurement_boundary": "per-frame GPU-active duration from PresentMon ETW; host present intervals are recorded separately",
            "warmup_frames_discarded": args.warmup_frames,
            "measured_frames_per_session": args.frames,
            "capture_guard_frames": CAPTURE_STARTUP_GUARD_FRAMES,
            "max_frames_per_session": args.warmup_frames + args.frames + CAPTURE_STARTUP_GUARD_FRAMES,
            "sessions_per_shader_resolution": args.sessions,
            "presentmon_integrity": "requires matching RetroArch PID rows, sufficient frame count, valid GPU-active and host-present intervals, no reported lost ETW events, and successful tool exit",
            "invalid_capture_policy": "invalid captures produce no frame-time or FPS value; there is no process-duration fallback",
            "scope_note": "GPU-active duration is per-frame GPU work reported by PresentMon, not an isolated shader invocation timer; host present cadence and display scanout are separate",
        },
        "measurements": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
