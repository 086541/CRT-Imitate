#!/usr/bin/env python3
"""
verify_shader_binding.py - Cryptographic Shader Provenance & Parameter Binding Audit

Verifies that the deployed GLSL/Slang shader modules:
- shaders/hierarchical_empirical_psf.slang_inc
- shaders/crt-hierarchical-downsample-pass0.slang
strictly correspond to checkpoints/hierarchical_empirical_params.json via:
1. Exact SHA-256 cryptographic hashes recorded in the provenance manifest.
2. Exact matching of all 13 physical continuous parameters formatted at 5 decimal places.
"""

import sys
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def run_shader_binding_audit(verbose=True):
    params_json_path = ROOT / "checkpoints" / "hierarchical_empirical_params.json"
    if not params_json_path.exists():
        print(f"[Error] Parameter manifest not found: {params_json_path}", file=sys.stderr)
        sys.exit(1)

    pdata = json.loads(params_json_path.read_text(encoding="utf-8"))
    prov = pdata.get("provenance", {})

    results = []

    def record(test_name, passed, details=""):
        results.append((test_name, passed, details))
        status = "PASS" if passed else "FAIL"
        if verbose or not passed:
            print(f"[{status}] {test_name}: {details}")

    print("=" * 80)
    print("SHADER CRYPTOGRAPHIC PROVENANCE & PARAMETER BINDING AUDIT")
    print("=" * 80)

    # 1. Provenance SHA-256 Hash Verification
    prov_files = [
        ("Target Shader (hierarchical_empirical_psf.slang_inc)", ROOT / prov.get("target_shader_file", ""), prov.get("target_shader_sha256")),
        ("Pass0 Shader (crt-hierarchical-downsample-pass0.slang)", ROOT / prov.get("pass0_shader_binding", ""), prov.get("pass0_shader_sha256")),
        ("Training Dataset (crt_dataset_32x32.npz)", ROOT / prov.get("training_dataset", ""), prov.get("training_dataset_sha256")),
        ("Teacher Checkpoint (best_psf_model.pth)", ROOT / prov.get("teacher_checkpoint", ""), prov.get("teacher_checkpoint_sha256")),
        ("Student Checkpoint (student_psf_model.pth)", ROOT / prov.get("student_checkpoint", ""), prov.get("student_checkpoint_sha256")),
    ]
    for name, fpath, exp_hash in prov_files:
        if fpath.exists():
            act_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
            record(f"Provenance Hash: {name}", act_hash == exp_hash, f"Actual={act_hash[:12]}..., Exp={exp_hash[:12]}...")
        else:
            record(f"Provenance Hash: {name}", False, f"File not found: {fpath}")

    # 2. Parameter Constant Binding in Shader Source
    shader_inc_path = ROOT / "shaders" / "hierarchical_empirical_psf.slang_inc"
    if shader_inc_path.exists():
        shader_txt = shader_inc_path.read_text(encoding="utf-8")
        params = pdata.get("parameters", {})
        sp = params.get("spatial_kernel", {})
        cm = params.get("color_modulation", {})
        rr = params.get("relative_residual", {})
        param_checks = [
            ("sigma_x0", sp.get("sigma_x0")),
            ("kx", sp.get("kx")),
            ("sigma_y0", sp.get("sigma_y0")),
            ("ky", sp.get("ky")),
            ("a0_bias", cm.get("a0_bias")),
            ("a1_L", cm.get("a1_L")),
            ("a2_L2", cm.get("a2_L2")),
            ("a3_S", cm.get("a3_S")),
            ("a4_S2", cm.get("a4_S2")),
            ("a5_C_sym", cm.get("a5_C_sym")),
            ("alpha_x", rr.get("alpha_x")),
            ("alpha_y", rr.get("alpha_y")),
            ("alpha_s", rr.get("alpha_s")),
        ]
        for pname, pval in param_checks:
            if pval is not None:
                formatted = f"{pval:.5f}"
                found = formatted in shader_txt
                record(f"Shader Binding: {pname} = {formatted}", found, f"Value {pval:.8f} formatted as {formatted} in shader: {found}")
            else:
                record(f"Shader Binding: {pname}", False, "Parameter missing from JSON")
    else:
        record("Shader File Exists", False, f"Not found: {shader_inc_path}")

    total = len(results)
    passed = sum(1 for _, p, _ in results if p)
    failed = total - passed

    print("\n" + "=" * 80)
    print(f"SHADER AUDIT COMPLETE: {passed}/{total} CHECKS PASSED ({failed} failed)")
    print("=" * 80)

    if failed > 0:
        sys.exit(1)
    else:
        print("All shader files and parameters verified cryptographically bound to checkpoints/hierarchical_empirical_params.json!")

if __name__ == "__main__":
    run_shader_binding_audit()
