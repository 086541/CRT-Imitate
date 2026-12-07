"""
Master reproduction runner for CRT-IMITATE research manuscript.

Covers all experimental workflows, benchmarks, and ablations in the paper:
1. Programmatic stimuli generation (I1-I8)
2. Independent testset quality evaluation (Variants A-D, Table 5)
3. Gaussian prefilter scale sensitivity analysis (Raw, 3x3, 7x7, Table 6)
4. 4K steady-state GPU timing & inter-batch variance (Table 2)
5. Multi-resolution latency across 4 standard viewports (Table 4)
6. RetroArch external baseline shader evaluation (Table 3)
7. Chromatic decoupling & orthogonal slice ablation (S & C_sym)
8. Four-tier distillation fidelity & ColorChecker 24 colorimetry
9. Comprehensive 249-point end-to-end manuscript consistency audit
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "reproduction" / "scripts"

PIPELINE_STAGES = [
    ("Stage 1: Generate Independent Stimuli (I1-I8)", "generate_independent_stimuli.py"),
    ("Stage 2: Evaluate Independent Testset (Variants A-D, Table 5)", "evaluate_independent_testset.py"),
    ("Stage 3: Filter Scale Sensitivity Analysis (Raw, 3x3, 7x7, Table 6)", "evaluate_filter_sensitivity.py"),
    ("Stage 4: 4K GPU Timing & Variance Benchmark (Table 2)", "benchmark_4k_timing.py"),
    ("Stage 5: Multi-Resolution Latency & Throughput Benchmark (Table 4)", "benchmark_multi_resolution.py"),
    ("Stage 6: RetroArch External Baselines Quality Evaluation (Table 3)", "evaluate_external_baselines.py"),
    ("Stage 7: Chromatic Decoupling & Orthogonal Slice Ablation", "ablation_study_sc.py"),
    ("Stage 8: Four-Tier Distillation Hierarchy & ColorChecker Benchmark", "evaluate_distillation_and_ablations.py"),
    ("Stage 9: Comprehensive 249-Point Manuscript Consistency Audit", "verify_paper_consistency.py"),
]

def run_script(script_name, extra_args=None):
    cmd = [sys.executable, str(SCRIPTS / script_name)]
    if extra_args:
        cmd.extend(extra_args)
    subprocess.run(cmd, cwd=ROOT, check=True)

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="Execute complete reproduction pipeline across all 9 experimental stages")
    mode.add_argument("--generate-stimuli", action="store_true", help="Generate 8 independent test stimuli (I1-I8)")
    mode.add_argument("--evaluate-independent", action="store_true", help="Evaluate independent testset across Variants A-D")
    mode.add_argument("--filter-sensitivity", action="store_true", help="Evaluate Gaussian prefilter scale sensitivity (Raw, 3x3, 7x7)")
    mode.add_argument("--benchmark-timing", action="store_true", help="Benchmark 4K steady-state GPU latency & batch variance")
    mode.add_argument("--benchmark-multi-res", action="store_true", help="Benchmark & tabulate multi-resolution latency across 4 viewports (Table 2)")
    mode.add_argument("--evaluate-baselines", action="store_true", help="Evaluate RetroArch external baseline captures (Table 1 baseline rows)")
    mode.add_argument("--ablation-sc", action="store_true", help="Evaluate chromatic decoupling & orthogonal slice ablation (S & C_sym)")
    mode.add_argument("--distillation-benchmark", action="store_true", help="Evaluate four-tier distillation fidelity & ColorChecker 24 colorimetry")
    mode.add_argument("--verify-consistency", action="store_true", help="Run comprehensive 140-point manuscript data consistency audit")
    mode.add_argument("--verify-shader-binding", action="store_true", help="Run cryptographic shader provenance & parameter binding audit")
    mode.add_argument("--build-paper", action="store_true", help="Compile manuscript PDFs (main.tex, main_en.tex, supplementary.tex) and verify end-to-end consistency")

    parser.add_argument("--frozen", action="store_true", default=True, help="Deterministic verification against frozen publication baselines (default)")
    parser.add_argument("--live", action="store_true", help="Execute live GPU hardware benchmarks on local active device instead of using publication frozen baselines")
    parser.add_argument("--skip-live", action="store_true", help="Skip live GPU timer queries in timing benchmarks (synonym for --frozen)")
    parser.add_argument("--recompute", action="store_true", help="Force recomputation of expensive benchmarks")
    args = parser.parse_args()

    # Determine whether live hardware execution is enabled
    is_live = args.live and not args.skip_live

    if args.all:
        print("\n" + "=" * 80)
        mode_str = "LIVE HOST PROFILING" if is_live else "FROZEN CLOSED-LOOP DETERMINISTIC VERIFICATION"
        print(f"STARTING COMPLETE CRT-IMITATE REPRODUCTION PIPELINE ({mode_str})")
        print("=" * 80)
        for idx, (title, script_name) in enumerate(PIPELINE_STAGES, 1):
            print(f"\n>>> [{idx}/{len(PIPELINE_STAGES)}] {title} ({script_name})")
            extra = []
            if not is_live and script_name in ["benchmark_4k_timing.py", "benchmark_multi_resolution.py"]:
                extra.append("--skip-live")
            if args.recompute and script_name in ["ablation_study_sc.py", "evaluate_external_baselines.py"]:
                extra.append("--recompute")
            run_script(script_name, extra)

        print("\n" + "=" * 80)
        print("ALL 9 REPRODUCTION STAGES COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        return

    # Single mode dispatch
    extra = []
    if not is_live:
        extra.append("--skip-live")
    if args.recompute:
        extra.append("--recompute")

    if args.generate_stimuli:
        run_script("generate_independent_stimuli.py")
    elif args.evaluate_independent:
        run_script("evaluate_independent_testset.py")
    elif args.filter_sensitivity:
        run_script("evaluate_filter_sensitivity.py")
    elif args.benchmark_timing:
        run_script("benchmark_4k_timing.py", extra if not is_live else [])
    elif args.benchmark_multi_res:
        run_script("benchmark_multi_resolution.py", extra if not is_live else [])
    elif args.evaluate_baselines:
        run_script("evaluate_external_baselines.py", [a for a in extra if a != "--skip-live"])
    elif args.ablation_sc:
        run_script("ablation_study_sc.py", [a for a in extra if a != "--skip-live"])
    elif args.distillation_benchmark:
        run_script("evaluate_distillation_and_ablations.py")
    elif args.verify_consistency:
        run_script("verify_paper_consistency.py")
    elif args.verify_shader_binding:
        run_script("verify_shader_binding.py")
    elif args.build_paper:
        run_script("build_and_verify_manuscripts.py")

if __name__ == "__main__":
    main()
