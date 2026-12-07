# CRT-Imitate

[English](README.en.md) | [简体中文](README.md)

> **Target venue**: *The Visual Computer* (Springer), submitted 2026-11-04  
> **Manuscript Title**: *Two-Stage Real-Time CRT Simulation via a Neural-Prior-Guided Analytical PSF*

A neural point-spread-function (PSF) prior derived from physical real CRT microscopic emissions, a hierarchical empirical analytical model, and high-fidelity real-time shaders with ultra-low computational overhead.

---

## Installation & Dataset Setup

### 1. Install Python Dependencies (Python 3.10+)

```bash
git clone https://github.com/086541/CRT-Imitate.git
cd CRT-Imitate
pip install -r requirements.txt
```

> If you plan to retrain the Teacher / Student neural networks on GPU, install a CUDA-enabled PyTorch build matching your driver. Default dependencies are sufficient for ModernGL shader evaluation and analytical fitting.

### 2. Download the Training Dataset (Optional, for Retraining / Hash Audit)

The compiled microscopy patch dataset `crt_dataset_32x32.npz` (134.5 MB, 65,536 samples) exceeds GitHub's 100 MB single-file limit and is hosted outside Git. To retrain from scratch or run `--verify-shader-binding`, download it from [GitHub Releases](https://github.com/086541/CRT-Imitate/releases) and place it at:

```text
dataset/crt_dataset_32x32.npz
```

---

## Real-Time Shader Usage (RetroArch / ShaderGlass)

The [`shaders/`](shaders/) directory provides four ready-to-use Slang presets compatible with RetroArch (Vulkan / GLCore) and [ShaderGlass](https://github.com/mausimus/ShaderGlass):

- `shaders/crt-hierarchical-downsampled.slangp` (**Variant C, proposed**: zero weight textures, pure ALU closed-form shader)
- `shaders/crt-neural-downsampled-16bit.slangp` (Variant A: 16-bit weight-texture neural shader)
- `shaders/crt-neural-downsampled.slangp` (Variant B: 8-bit weight-texture neural shader)
- `shaders/crt-analytical-downsampled.slangp` (Variant D: fixed-gain ablation baseline)

To apply the shaders over arbitrary Windows desktop windows/games, install ShaderGlass from its official repository and select `Shader -> Import custom` to load any `.slangp` preset above.

---

## Offline Training & Knowledge Distillation Workflow

1. `calibrate.py` / `capture.py` / `preprocess.py`: Homography calibration, hexagonal excitation capture, and sensor-aligned patch extraction;
2. `train.py`: Trains the Teacher PSF network (`CRTDynamicPSFNet`, 4,803 parameters -> `checkpoints/best_psf_model.pth`);
3. `student.py`: Distills the teacher manifold to the compact Student MLP (`CompactStudentPSFNet`, 401 parameters -> `checkpoints/student_psf_model.pth`);
4. `fit_empirical.py`: Fits the 13-parameter hierarchical analytical model via nonlinear least squares, exporting `checkpoints/hierarchical_empirical_params.json` and `shaders/hierarchical_empirical_psf.slang_inc`.

---

## Paper Experiment Reproduction Pipeline

This repository provides a unified entry point [`reproduce_all_benchmarks.py`](reproduce_all_benchmarks.py) covering stimulus generation, independent evaluation, GPU timing, ablations, and shader provenance checks:

```bash
# Quick start: generate stimuli, evaluate Variants A-D, and verify shader binding
python reproduce_all_benchmarks.py --generate-stimuli
python reproduce_all_benchmarks.py --evaluate-independent
python reproduce_all_benchmarks.py --verify-shader-binding
```

Available stages:

| Command | Stage description | Paper location | Key output assets |
| :--- | :--- | :--- | :--- |
| `python reproduce_all_benchmarks.py --generate-stimuli` | Generate eight independent unbiased test stimuli (I1–I8) | Section 5 | `reproduction/data/stimuli/` |
| `python reproduce_all_benchmarks.py --evaluate-independent` | Evaluate four representation variants (A–D) on independent test stimuli | Table 5 (`tab:ablation_res`), Supplementary Table S3 | `reproduction/data/benchmarks/independent/independent_test_evaluation.json` |
| `python reproduce_all_benchmarks.py --filter-sensitivity` | Analyze Gaussian prefilter scale sensitivity (Raw, 3×3, and 7×7) | Table 6 (`tab:filter_sens`) | `reproduction/data/benchmarks/metric_filter_sensitivity.json` |
| `python reproduce_all_benchmarks.py --benchmark-timing` | Measure steady-state 4K UHD GPU latency and inter-batch variance (300 frames) | Table 2 (`tab:gpu_latency`) | `reproduction/data/benchmarks/final_pipeline_timing.json` |
| `python reproduce_all_benchmarks.py --benchmark-multi-res` | Off-screen OpenGL GPU Timer Query latencies across four viewports (960×720, 1280×960, 1600×1200, 2048×1536) | Table 4 (`tab:multi_res_perf`) | Multi-resolution timing JSON |
| `python reproduce_all_benchmarks.py --evaluate-baselines` | Compare against native RetroArch baselines (Royale/Guest/Lottes) in dual domains | Table 3 (`tab:quality_res`) | Baseline evaluation JSON |
| `python reproduce_all_benchmarks.py --ablation-sc` | Controlled orthogonal-slice ablations of saturation and cross-channel interactions | Sections 4.2 and 6 | `checkpoints/sc_ablation_results.json` |
| `python reproduce_all_benchmarks.py --distillation-benchmark` | Evaluate four-tier distillation hierarchy and 24-patch ColorChecker colorimetry | Section 6 | `checkpoints/four_tier_benchmark.json`, `colorchecker_benchmark_table.md` |
| `python reproduce_all_benchmarks.py --verify-consistency` | Cross-check manuscript numerical assertions (requires archived benchmark JSONs) | All tables and text claims | Consistency report |
| `python reproduce_all_benchmarks.py --verify-shader-binding` | Verify SHA-256 provenance and 13-parameter shader binding (requires `crt_dataset_32x32.npz`) | Shader implementation | 18/18 verified bound |
| `python reproduce_all_benchmarks.py --build-paper` | Compile publication PDFs with XeLaTeX and run consistency audit | `main_en.pdf`, `main.pdf`, `supplementary.pdf` | Automated build |

> **Execution modes:**
> - **Default mode (`--frozen`)**: Skips local 4K/multi-resolution live timer queries; `--evaluate-independent` re-renders all four shader variants via ModernGL on the host machine and requires an active OpenGL context.
> - **Live hardware measurement (`--live`)**: Runs live ModernGL OpenGL timer queries on the local GPU to measure hardware latency on your machine.

---

## Core Assets and Directory Structure

- **Manuscript Sources and Compiled PDFs**: `paper_documents/paper_springer/`
  - `main_en.pdf` / `main.pdf`: Main manuscript (12 pages)
  - `supplementary.pdf`: Supplementary material (8 pages)
- **Calibration & Dataset Metadata**: `dataset/` (`calib_src_pts.npy`, `homography.npy`, `split_indices.npz`, and [`dataset/README.md`](dataset/README.md))
- **Model Checkpoints and Analytical Parameters**: `checkpoints/`
  - `checkpoints/best_psf_model.pth` (Teacher neural network, 4,803 parameters)
  - `checkpoints/student_psf_model.pth` (Distilled Student neural network, 401 parameters)
  - `checkpoints/hierarchical_empirical_params.json` (Variant C hierarchical empirical formulation, 13 fitted parameters)
  - `checkpoints/four_tier_benchmark.json` and `checkpoints/sc_ablation_results.json`
- **Real-Time Shader Presets**: `shaders/`
  - `shaders/crt-hierarchical-downsampled.slangp` (Variant C proposed shader)
  - `shaders/hierarchical_empirical_psf.slang_inc` (13-parameter header)
- **Procedural Reference Model**: `generate_reference.py` and `crt_reference_spec.json`
- **Reproduction Runner & Scripts**: `reproduce_all_benchmarks.py` and `reproduction/`

---

## Citation

If you find this code or shader useful in your research, please cite:

```bibtex
@article{zhao2026crtimitate,
  title   = {Two-Stage Real-Time CRT Simulation via a Neural-Prior-Guided Analytical PSF},
  author  = {Zhao, Sijie and Cheng, Xinyu and Niu, Kun},
  journal = {The Visual Computer (submitted manuscript)},
  year    = {2026},
  url     = {https://github.com/086541/CRT-Imitate}
}
```

## License

This repository's source code and shaders are released under the [MIT License](LICENSE).
