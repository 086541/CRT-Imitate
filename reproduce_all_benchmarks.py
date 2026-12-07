"""
CRT-IMITATE Master Reproduction Entry Point

Unified reproduction runner for all experiments, tables, benchmarks, and ablations in the paper.

Usage:
  # Execute complete reproduction pipeline (all 9 stages in sequence)
  python reproduce_all_benchmarks.py --all                    # Default frozen deterministic verification
  python reproduce_all_benchmarks.py --all --live             # Optional live GPU hardware profiling

  # Individual experimental stages:
  python reproduce_all_benchmarks.py --generate-stimuli        # Stage 1: Generate 8 test stimuli (I1-I8)
  python reproduce_all_benchmarks.py --evaluate-independent     # Stage 2: Evaluate independent testset (Variants A-D, Table 5)
  python reproduce_all_benchmarks.py --filter-sensitivity       # Stage 3: Prefilter scale sensitivity (Raw, 3x3, 7x7, Table 6)
  python reproduce_all_benchmarks.py --benchmark-timing         # Stage 4: 4K steady-state GPU latency & batch variance (Table 2)
  python reproduce_all_benchmarks.py --benchmark-multi-res      # Stage 5: Multi-resolution timing at 4 standard viewports (Table 4)
  python reproduce_all_benchmarks.py --evaluate-baselines       # Stage 6: RetroArch external baselines (Table 3)
  python reproduce_all_benchmarks.py --ablation-sc              # Stage 7: Chromatic decoupling & orthogonal slice ablation
  python reproduce_all_benchmarks.py --distillation-benchmark   # Stage 8: Four-tier distillation hierarchy & ColorChecker
  python reproduce_all_benchmarks.py --verify-consistency       # Stage 9: Comprehensive 249-point manuscript consistency audit
  python reproduce_all_benchmarks.py --verify-shader-binding    # Cryptographic shader provenance & parameter binding audit
  python reproduce_all_benchmarks.py --build-paper              # Automated XeLaTeX compilation & PDF consistency audit
"""

import os
import sys
import subprocess

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
REP_RUNNER = os.path.join(ROOT_DIR, "reproduction", "run.py")

def main():
    if not os.path.exists(REP_RUNNER):
        print(f"[ERROR] Master runner not found at: {REP_RUNNER}")
        sys.exit(1)

    py_bin = sys.executable
    args = sys.argv[1:]
    
    if not args:
        cmd = [py_bin, REP_RUNNER, "--all"]
    else:
        cmd = [py_bin, REP_RUNNER] + args

    print(f"Delegating to reproduction runner: {' '.join(cmd)}")
    res = subprocess.run(cmd, cwd=ROOT_DIR)
    sys.exit(res.returncode)

if __name__ == "__main__":
    main()
