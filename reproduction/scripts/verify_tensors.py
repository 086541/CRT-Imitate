"""
Module: verify_tensors.py
Purpose: Strict, reproducible tensor-by-tensor identity verification between PyTorch checkpoint (.pth) and NumPy export (.npz).
"""
import os
import sys
import numpy as np
import torch

def verify_pth_vs_npz(pth_path, npz_path):
    print("=" * 80)
    print("TENSOR-BY-TENSOR VERIFICATION: PYTORCH CHECKPOINT vs NUMPY EXPORT")
    print(f"  Checkpoint: {pth_path}")
    print(f"  NumPy NPZ:  {npz_path}")
    print("=" * 80)

    if not os.path.exists(pth_path):
        raise FileNotFoundError(f"Checkpoint not found: {pth_path}")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ file not found: {npz_path}")

    ckpt = torch.load(pth_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        pth_state = dict(ckpt["model_state_dict"])
        for extra in ["base_sigma_x", "base_sigma_y", "base_sigma"]:
            if extra in ckpt and extra not in pth_state:
                pth_state[extra] = torch.tensor(ckpt[extra])
    elif isinstance(ckpt, dict):
        pth_state = dict(ckpt)
    else:
        raise ValueError("Unexpected checkpoint structure")

    npz_data = np.load(npz_path, allow_pickle=False)

    pth_keys = set(pth_state.keys())
    npz_keys = set(npz_data.files)

    print(f"\nPTH Keys count: {len(pth_keys)}")
    print(f"NPZ Keys count: {len(npz_keys)}")
    
    missing_in_npz = pth_keys - npz_keys
    extra_in_npz = npz_keys - pth_keys
    if missing_in_npz:
        print(f"  [WARNING] Keys present in PTH but missing in NPZ: {missing_in_npz}")
    if extra_in_npz:
        print(f"  [WARNING] Keys present in NPZ but missing in PTH: {extra_in_npz}")

    common_keys = sorted(list(pth_keys.intersection(npz_keys)))

    print("\nDetailed Tensor Comparison Table:")
    header = f"{'Tensor Name':<16} | {'Shape':<10} | {'PTH Range [Min, Max]':<26} | {'NPZ Range [Min, Max]':<26} | {'Max Abs Err':<12} | {'Rel Err (L2)':<12}"
    print(header)
    print("-" * len(header))

    all_match_bitwise = True
    all_match_float32 = True

    for k in common_keys:
        t_pth = pth_state[k].detach().cpu().numpy().astype(np.float64)
        t_npz = npz_data[k].astype(np.float64)

        shape_str = str(list(t_pth.shape))
        pth_range = f"[{t_pth.min():+.6f}, {t_pth.max():+.6f}]"
        npz_range = f"[{t_npz.min():+.6f}, {t_npz.max():+.6f}]"

        abs_diff = np.abs(t_pth - t_npz)
        max_abs = float(np.max(abs_diff))
        
        norm_pth = np.linalg.norm(t_pth)
        if norm_pth > 1e-12:
            rel_err = float(np.linalg.norm(abs_diff) / norm_pth)
        else:
            rel_err = float(np.linalg.norm(abs_diff))

        if max_abs > 0.0:
            all_match_bitwise = False
        if max_abs > 1e-6:
            all_match_float32 = False

        print(f"{k:<16} | {shape_str:<10} | {pth_range:<26} | {npz_range:<26} | {max_abs:<12.2e} | {rel_err:<12.2e}")

    print("-" * len(header))
    if all_match_bitwise:
        print("[VERIFICATION RESULT] ALL TENSORS ARE BIT-EXACT IDENTICAL (Max Abs Err = 0.00e+00).")
    elif all_match_float32:
        print("[VERIFICATION RESULT] ALL TENSORS MATCH WITHIN FLOAT32 EPSILON (Max Abs Err < 1e-6).")
    else:
        print("[VERIFICATION RESULT] DISCREPANCIES DETECTED BETWEEN PTH AND NPZ.")
    print("=" * 80)

if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pth = os.path.join(base, "checkpoints", "best_psf_model.pth")
    npz = os.path.join(base, "checkpoints", "crt_psf_weights.npz")
    verify_pth_vs_npz(pth, npz)
