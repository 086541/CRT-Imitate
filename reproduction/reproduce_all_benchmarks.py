"""
CRT-IMITATE Master Reproduction Entry Point (reproduction/ folder shortcut)

Usage:
  python reproduction/reproduce_all_benchmarks.py --all
"""

import os
import sys
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "reproduction" else SCRIPT_DIR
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
