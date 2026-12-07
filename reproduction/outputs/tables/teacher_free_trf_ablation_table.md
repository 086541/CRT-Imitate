# Single-Variable `float64 TRF` Ablation: Neural Teacher Prior vs. Teacher-Free Direct Fitting

- **Generated At**: `2026-11-14 11:52:55`
- **Verification Script**: `reproduction/scripts/verify_convergence_and_multiseed.py`
- **Raw Audit JSON**: `checkpoints/teacher_free_multiseed_audit.json`
- **Reference Variant C Parameters**: `checkpoints/hierarchical_empirical_params.json` (`fit_empirical.py`)
- **Dataset Partitions (`dataset/crt_dataset_32x32.npz`, `checkpoints/split_indices.npz`)**: `Train = 52,430` / `Val = 6,553` / `Test = 6,553` (`0` pairwise overlap across all splits)

---

## 1. Controlled Experimental Protocol (Single-Variable Isolation)

All three optimization tracks share the exact same optimization solver, double precision, parameter constraints, and unbiased multi-seed initializations so that the **presence and form of the Neural Teacher Prior** is the sole independent variable:

1. **Optimizer & Precision**: `scipy.optimize.least_squares(..., method="trf", max_nfev=150)` in double precision (`float64`).
2. **Box Constraints**: Identical 13-parameter bounds `BOUNDS_LOWER` / `BOUNDS_UPPER` matching `fit_empirical.py`.
3. **Unbiased Multi-Seed Initialization**: Five independent seeds `[42, 101, 555, 777, 2026]` perturbed around an uninformed physical baseline `NEUTRAL_INIT = [0.35, 0.10, 0.45, 0.15, -0.50, 0.0, ..., 0.0]` (zeroed higher-order chromatic and coupled-residual terms `a1..a5 = 0, al_x = al_y = al_s = 0`) by `±10%` of each dimension's box span (`uniform(-0.10, 0.10) * (BOUNDS_UPPER - BOUNDS_LOWER)`). Track A and Track B share the exact same per-seed `(init_p, x_sub)` (`768` hexagonal training patches).
4. **Tracks Compared**:
   - **Track A (`raw_patch_trf`)**: Teacher-free direct TRF minimizing residual norm against raw microscopic captures `y_raw`.
   - **Track B (`teacher_patch_trf`)**: Identical 32×32 hexagonal patch TRF on identical `(x_sub, init_p)`, changing only the regression target to 6-Teacher Ensemble predictions `y_teacher`.
   - **Track C (`teacher_manifold_trf`)**: Direct `float64 TRF` on **per-seed** `40,000` scalar phase-space samples extracted from the 6-Teacher Ensemble (`seed in [42, 101, 555, 777, 2026]`), using `2.0×` center weighting (`|dx| < 0.02 & |dy| < 0.02`) matching `fit_empirical.py` (without Ridge warm-start).
5. **Unbiased Held-Out Evaluation**:
   - Dense scalar manifold fidelity is evaluated on an **independent `20,000`-point held-out manifold** (`seed=9999`).
   - Patch sensor alignment and patch Teacher distillation fidelity are both evaluated over the **entire `6,553`-sample held-out test split**.
   - End-to-end macro rendering quality is evaluated across all 8 programmatic test scenes (`I1–I8`, `960×720`) through the locked two-pass Slang-to-GLSL ModernGL pipeline.

---

## 2. 5-Seed Summary Comparison (Mean ± Std)

| Metric | `raw_patch_trf` (Teacher-Free) | `teacher_patch_trf` (Same Patches, Teacher Target) | `teacher_manifold_trf` (Per-Seed 40k Manifold) | Paper Ref (`Variant C`) |
| :--- | :---: | :---: | :---: | :---: |
| **KKT Optimality (Mean / Max)** | `2.144` / `4.700` | `1.567e-02` / `3.816e-02` | `6.026e-05` / `1.032e-04` | — |
| **Box-Bound Hits (out of 13)** | `3.8` (range `[3, 4]`) | `0` (range `[0, 0]`) | `0` (range `[0, 0]`) | `0` |
| **Test Sensor PSNR (6,553 patches)** | `13.518 ± 0.000 dB` *(MSE bias)* | `12.878 ± 0.001 dB` | `12.843 ± 0.001 dB` | `12.843 dB` |
| **Test Sensor MAE (L1, 6,553)** | `0.15349 ± 0.00041` *(+5.6% worse)* | `0.14577 ± 0.00001` | `0.14534 ± 0.00003` | `0.14535` |
| **Predicted Test Mean (Raw=0.1449)** | `0.1393 ± 0.0014` *(tail inflation)* | `0.0880 ± 0.0000` | `0.0855 ± 0.0001` | `0.0855` |
| **Held-Out Manifold Distill (20k)** | `19.920 ± 0.146 dB` | `34.433 ± 0.024 dB` | `34.856 ± 0.003 dB` | `34.858 dB` |
| **Full Test Patch Distill (6,553)** | `21.445 ± 0.190 dB` | `35.953 ± 0.000 dB` | `35.699 ± 0.007 dB` | `35.689 dB` |
| **Param L2 Drift vs. Variant C** | `2.0884 ± 0.1607` | `0.5097 ± 0.0202` | `0.0464 ± 0.0310` | `0.0000` |
| **Single-Spot Edge `(-2, 0)`** | `0.06916 ± 0.00752` *(~798×)* | `0.00007 ± 0.00000` | `0.00008 ± 0.00000` | `0.00009` |
| **Single-Spot Total Flux Sum** | `165.63 ± 11.95` *(2.87×)* | `56.33 ± 0.11` | `57.36 ± 0.22` | `57.69` |
| **Macro `I1–I8` (`7×7`) PSNR** | `27.233 ± 0.034 dB` *(-1.01 dB)* | `28.238 ± 0.012 dB` | `28.232 ± 0.004 dB` | `28.239 dB` |
| **Macro `I1–I8` (`7×7`) SSIM** | `0.92890 ± 0.00020` | `0.93275 ± 0.00002` | `0.93275 ± 0.00001` | `0.93276` |
| **Macro `I1–I8` (`7×7`) $\Delta E_{00}$** | `3.694 ± 0.023` | `3.619 ± 0.001` | `3.604 ± 0.001` | `3.604` |
| **Macro `I1–I8` Raw PSNR / `I3` CTR** | `23.525 dB` / `0.8268` | `23.789 dB` / `0.7984` | `23.816 dB` / `0.7915` | `23.816 dB` / `0.7915` |

> **Why `raw_patch_trf` Achieves Higher Raw Patch MSE PSNR (`13.518 dB`) Yet Fails Physically**:
> Raw microscope patches `y_raw` contain Pass 1 aperture-grille bright/dark stripe modulation and multi-block scatter (pixel mean `0.1449` across the test set), whereas Pass 0 models the grille-free electron beam spot (mean `0.0855–0.0885` under the Teacher Ensemble trained with `L1 + Cosine_Chroma` and hard single-spot physical bounds). Without the Neural Teacher Prior, L2 TRF exploits the unbounded `(1 + R)` residual factor (`al_x = +0.83, al_y = +0.71, al_s = +0.60`, pushing `1 + R` to `6–7×` at the 6 hexagonal neighbor distances `r = 2.0`) and saturates `sx0, kx, ky` to upper bounds (`0.60, 0.30, 0.50`) to pour neighbor tail energy into the central window—raising the predicted mean to `0.1393` and lowering L2 MSE (`13.518 dB`) while **worsening per-pixel L1 MAE (`0.15349` vs. `0.14534`)**, inflating single-spot flux `2.87×` (`165.63` vs. `57.69`), causing ~798× edge leakage (`0.06916`), and **degrading end-to-end `I1–I8` macro rendering by `-1.01 dB` (`27.233 dB` vs. `28.239 dB`)**.

---

## 3. Parameter Convergence Stability Across 5 Seeds (Mean ± Std)

| Parameter | Paper Ref (`Variant C`) | Bounds `[Low, High]` | `raw_patch_trf` | `teacher_patch_trf` | `teacher_manifold_trf` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sx0` | `0.40403` | `[0.20, 0.60]` | `0.60000 ± 0.0000` *(HIGH)* | `0.42758 ± 0.0009` | `0.40432 ± 0.0005` |
| `kx` | `0.07451` | `[-0.10, 0.30]` | `0.30000 ± 0.0000` *(HIGH)* | `0.04182 ± 0.0015` | `0.07427 ± 0.0010` |
| `sy0` | `0.50170` | `[0.30, 0.70]` | `0.44951 ± 0.0185` | `0.54714 ± 0.0027` | `0.49941 ± 0.0012` |
| `ky` | `0.19641` | `[0.05, 0.50]` | `0.49500 ± 0.0089` *(~HIGH)* | `0.19953 ± 0.0041` | `0.19890 ± 0.0053` |
| `a0` | `-0.62228` | `[-2.00, 0.00]` | `-1.99998 ± 0.0000` *(LOW)* | `-0.71800 ± 0.0056` | `-0.62226 ± 0.0008` |
| `a1` | `0.05923` | `[-1.00, 1.00]` | `0.51373 ± 0.2456` | `0.35377 ± 0.0121` | `0.05605 ± 0.0073` |
| `a2` | `-0.02237` | `[-1.00, 1.00]` | `-0.29303 ± 0.2889` | `-0.36390 ± 0.0202` | `-0.03088 ± 0.0214` |
| `a3` | `0.07096` | `[-1.00, 1.00]` | `-0.40013 ± 0.2464` | `-0.00662 ± 0.0137` | `0.07934 ± 0.0206` |
| `a4` | `-0.04938` | `[-1.00, 1.00]` | `0.20743 ± 0.2651` | `0.02936 ± 0.0107` | `-0.05939 ± 0.0249` |
| `a5` | `0.04504` | `[-1.00, 1.00]` | `0.41017 ± 0.0625` | `0.08340 ± 0.0031` | `0.04524 ± 0.0058` |
| `al_x` | `0.09670` | `[-1.00, 5.00]` | `0.82613 ± 0.0933` | `0.13953 ± 0.0023` | `0.08869 ± 0.0061` |
| `al_y` | `0.33205` | `[-1.00, 5.00]` | `0.70689 ± 0.0485` | `0.16657 ± 0.0049` | `0.33777 ± 0.0315` |
| `al_s` | `-0.19722` | `[-1.00, 5.00]` | **`+0.60305 ± 0.0636`** *(Sign flip)* | `-0.18969 ± 0.0041` | `-0.18983 ± 0.0068` |

---

## 4. Per-Seed Detailed Breakdown

### Track A: `raw_patch_trf` (Teacher-Free Direct TRF)

| Seed | `nfev / njev` | Optimality | Bounds Hit | Train / Val / Test Sensor PSNR (dB) | Test MAE / PredMean | Mani (20k) / Patch (6,553) Distill (dB) | Edge `(-2,0)` / Flux | `I1–I8` PSNR / $\Delta E_{00}$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `42` | `24 / 22` | `1.310e+00` | `sx0=H, kx=H, ky=H, a0=L` | `13.549 / 13.526 / 13.519` | `0.15373 / 0.1401` | `19.71 / 21.28` | `0.0768 / 180.66` | `27.27 / 3.674` |
| `101` | `62 / 57` | `1.283e+00` | `sx0=H, kx=H, ky=H, a0=L` | `13.549 / 13.525 / 13.518` | `0.15268 / 0.1367` | `19.94 / 21.73` | `0.0679 / 160.62` | `27.25 / 3.680` |
| `555` | `20 / 18` | `8.522e-01` | `sx0=H, kx=H, ky=H, a0=L` | `13.548 / 13.525 / 13.518` | `0.15369 / 0.1397` | `19.99 / 21.48` | `0.0587 / 153.75` | `27.26 / 3.674` |
| `777` | `28 / 23` | `4.700e+00` | `sx0=H, kx=H, ky=H, a0=L` | `13.549 / 13.526 / 13.518` | `0.15354 / 0.1391` | `20.14 / 21.54` | `0.0639 / 153.90` | `27.18 / 3.729` |
| `2026` | `27 / 22` | `2.574e+00` | `sx0=H, kx=H, a0=L` | `13.548 / 13.525 / 13.518` | `0.15379 / 0.1408` | `19.82 / 21.19` | `0.0785 / 179.20` | `27.20 / 3.714` |

### Track B: `teacher_patch_trf` (Identical Patches, Teacher Target)

| Seed | `nfev / njev` | Optimality | Bounds Hit | Train / Val / Test Sensor PSNR (dB) | Test MAE / PredMean | Mani (20k) / Patch (6,553) Distill (dB) | Edge `(-2,0)` / Flux | `I1–I8` PSNR / $\Delta E_{00}$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `42` | `56 / 42` | `5.450e-03` | `None` | `12.903 / 12.884 / 12.880` | `0.14577 / 0.0881` | `34.43 / 35.95` | `0.0001 / 56.39` | `28.22 / 3.618` |
| `101` | `54 / 39` | `2.239e-02` | `None` | `12.901 / 12.882 / 12.878` | `0.14576 / 0.0880` | `34.46 / 35.95` | `0.0001 / 56.50` | `28.23 / 3.620` |
| `555` | `53 / 39` | `5.359e-03` | `None` | `12.900 / 12.882 / 12.877` | `0.14578 / 0.0880` | `34.45 / 35.95` | `0.0001 / 56.33` | `28.25 / 3.620` |
| `777` | `49 / 39` | `6.979e-03` | `None` | `12.900 / 12.881 / 12.877` | `0.14577 / 0.0880` | `34.39 / 35.95` | `0.0001 / 56.16` | `28.23 / 3.619` |
| `2026` | `53 / 43` | `3.816e-02` | `None` | `12.901 / 12.883 / 12.878` | `0.14577 / 0.0880` | `34.44 / 35.95` | `0.0001 / 56.29` | `28.25 / 3.621` |

### Track C: `teacher_manifold_trf` (Per-Seed 40k Teacher Manifold Direct TRF)

| Seed | `nfev / njev` | Optimality | Bounds Hit | Train / Val / Test Sensor PSNR (dB) | Test MAE / PredMean | Mani (20k) / Patch (6,553) Distill (dB) | Edge `(-2,0)` / Flux | `I1–I8` PSNR / $\Delta E_{00}$ |
| :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `42` | `18 / 14` | `4.211e-05` | `None` | `12.865 / 12.847 / 12.843` | `0.14535 / 0.0855` | `34.86 / 35.69` | `0.0001 / 57.69` | `28.24 / 3.604` |
| `101` | `18 / 14` | `5.076e-05` | `None` | `12.867 / 12.848 / 12.845` | `0.14537 / 0.0857` | `34.86 / 35.69` | `0.0001 / 57.21` | `28.23 / 3.603` |
| `555` | `17 / 12` | `1.032e-04` | `None` | `12.866 / 12.848 / 12.844` | `0.14530 / 0.0854` | `34.85 / 35.71` | `0.0001 / 57.18` | `28.23 / 3.603` |
| `777` | `20 / 15` | `5.165e-05` | `None` | `12.864 / 12.845 / 12.842` | `0.14529 / 0.0853` | `34.86 / 35.70` | `0.0001 / 57.16` | `28.24 / 3.605` |
| `2026` | `18 / 14` | `5.364e-05` | `None` | `12.866 / 12.848 / 12.844` | `0.14538 / 0.0857` | `34.86 / 35.71` | `0.0001 / 57.55` | `28.23 / 3.606` |
