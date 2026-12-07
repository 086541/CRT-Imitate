import hashlib
import json
import platform
from pathlib import Path

import cv2
import numpy as np

from evaluate_independent_testset import (
    calc_psnr, calc_ssim, csu, generate_crt_reference,
)

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "reproduction/data/benchmarks"
OUT = BENCH / "metric_filter_sensitivity.json"
METHODS = {
    "MLP_16bit": "Variant_A_Neural_16bit",
    "ClosedForm": "Variant_C_Hierarchical",
}
FILTERS = {
    "raw": None,
    "weak_3x3_sigma0.6": (3, 0.6),
    "reported_7x7_sigma1.2": (7, 1.2),
}
METRICS = ("psnr", "ssim", "delta_e00")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", default=None)
    parser.add_argument("--output", "-o", default=None)
    args = parser.parse_args()

    igpu_q = BENCH / "independent/igpu_independent_test_evaluation.json"
    dgpu_q = BENCH / "independent/independent_test_evaluation.json"

    if args.quality:
        quality_path = Path(args.quality).resolve()
    elif igpu_q.exists() and (not dgpu_q.exists() or igpu_q.stat().st_mtime > dgpu_q.stat().st_mtime):
        quality_path = igpu_q.resolve()
    else:
        quality_path = dgpu_q.resolve()

    out_path = Path(args.output).resolve() if args.output else (BENCH / "igpu_metric_filter_sensitivity.json" if quality_path == igpu_q.resolve() else OUT)

    if quality_path.exists():
        quality = json.loads(quality_path.read_text(encoding="utf-8"))
    else:
        # The scene-level quality JSON is optional after cleanup. Reuse the
        # retained frozen filter evidence for render names and reported scores.
        frozen = json.loads(OUT.read_text(encoding="utf-8"))
        quality = {"per_scene": {}}
        render_names = {
            "MLP_16bit": "Variant_A_Neural_16bit",
            "ClosedForm": "Variant_C_Hierarchical",
        }
        for scene, row in frozen["per_scene"].items():
            variants = {}
            for method, variant_key in render_names.items():
                render = BENCH / "independent/renders" / (
                    f"independent_{variant_key}_{scene}.png")
                variants[variant_key] = {
                    "render_file": render.name,
                    "render_sha256": sha(render),
                    **row[method]["reported_7x7_sigma1.2"],
                }
            quality["per_scene"][scene] = {"variants": variants}
    stimulus_dir = ROOT / "reproduction/data/stimuli"
    stimulus_manifest = stimulus_dir / "independent_stimuli_manifest.json"
    stimuli = json.loads(stimulus_manifest.read_text(encoding="utf-8"))["stimuli"]
    source_files = [stimulus_manifest, Path(__file__).resolve(),
        (ROOT / "reproduction/scripts/evaluate_independent_testset.py").resolve(),
        (ROOT / "reproduction/scripts/color_science_util.py").resolve(),
        (ROOT / "generate_reference.py").resolve(),
        (ROOT / "crt_reference_spec.json").resolve()]
    if quality_path.exists():
        source_files.insert(0, quality_path)
    sources = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_files}
    renders_dir = BENCH / "independent/igpu_renders" if quality_path == igpu_q.resolve() else BENCH / "independent/renders"
    scenes = {}
    baseline_error = 0.0
    for scene, record in quality["per_scene"].items():
        stimulus = stimulus_dir / (scene + ".png")
        assert sha(stimulus) == stimuli[stimulus.name]["sha256"], scene
        sources[stimulus.relative_to(ROOT).as_posix()] = sha(stimulus)
        original = cv2.imread(str(stimulus))
        assert original is not None
        reference = generate_crt_reference(original)
        scenes[scene] = {}
        for method, variant_key in METHODS.items():
            v_info = record["variants"][variant_key]
            render = renders_dir / v_info["render_file"]
            if not render.exists():
                fallback_dir = BENCH / "independent/renders" if renders_dir != BENCH / "independent/renders" else BENCH / "independent/igpu_renders"
                render = fallback_dir / v_info["render_file"]
            assert sha(render) == v_info["render_sha256"], str(render)
            sources[render.relative_to(ROOT).as_posix()] = sha(render)
            output = cv2.imread(str(render))
            assert output is not None and output.shape == reference.shape == (720, 960, 3)
            scores = {}
            for label, setting in FILTERS.items():
                a, b = output, reference
                if setting is not None:
                    size, sigma = setting
                    a = cv2.GaussianBlur(a, (size, size), sigma, borderType=cv2.BORDER_DEFAULT)
                    b = cv2.GaussianBlur(b, (size, size), sigma, borderType=cv2.BORDER_DEFAULT)
                scores[label] = {
                    "psnr": calc_psnr(a, b), "ssim": calc_ssim(a, b),
                    "delta_e00": csu.calc_image_ciede2000(a, b),
                }
            for metric in METRICS:
                error = abs(scores["reported_7x7_sigma1.2"][metric] - v_info[metric])
                baseline_error = max(baseline_error, error)
                assert error < 1e-8, (scene, method, metric, error)
            scenes[scene][method] = scores
    assert len(scenes) == 8
    summary = {label: {method: {
        metric: float(np.mean([row[method][label][metric] for row in scenes.values()]))
        for metric in METRICS
    } for method in METHODS} for label in FILTERS}
    differences = {label: {
        metric: summary[label]["ClosedForm"][metric] - summary[label]["MLP_16bit"][metric]
        for metric in METRICS
    } for label in FILTERS}
    result = {
        "protocol": "I1-I8-frozen-render-filter-sensitivity",
        "source_sha256": sources,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__},
        "evaluation": {
            "resolution": [960, 720], "scenes": 8, "methods": list(METHODS.keys()),
            "filters": {key: None if value is None else {"kernel_size": value[0], "sigma": value[1]} for key, value in FILTERS.items()},
            "filter_domain": "8-bit encoded BGR, before metric conversion, matching Revision 9",
            "border": "OpenCV BORDER_DEFAULT (reflect101)",
            "aggregation": "arithmetic mean of per-scene metrics; no pixel pooling or significance claim",
            "parameters_refit": False,
        },
        "reported_protocol_max_abs_difference": baseline_error,
        "per_scene": scenes, "macro_averages": summary,
        "closedform_minus_mlp_macro": differences,
        "interpretation": "Across these three settings, ClosedForm has slightly higher macro PSNR and lower DeltaE00, but slightly lower SSIM. Absolute agreement changes substantially with filtering; this does not establish identical high-frequency structure or generalize to other filters/scenes.",
    }
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out_path), "baseline_max_error": baseline_error, "macro_averages": summary}, indent=2))


if __name__ == "__main__":
    main()
