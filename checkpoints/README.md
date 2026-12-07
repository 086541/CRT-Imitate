# Checkpoint Provenance & Model State Archive

This directory stores neural network weights, calibration parameters, and ablation outputs for the CRT point-spread function simulation project.

## Checkpoint Registry & Provenance

### 1. `best_psf_model.pth` (Teacher Network / Variant A Backbone)
- **Model Architecture**: `CRTDynamicPSFNet` (6 inputs -> 64 -> 64 -> 3 Sigmoid outputs, parameterized base sigmas $\sigma_x, \sigma_y$).
- **Parameters**: 4,803 parameters.
- **Training Data**: 65,536 hexagonal CRT excitation patch samples (`dataset/crt_dataset_32x32.npz`).
- **Data Split**: 80% train (52,430 samples), 10% validation (6,553 samples), and 10% test (6,553 samples), with strictly disjoint split indices archived in `checkpoints/split_indices.npz`.
- **Historical Provenance Note**: The release checkpoint `best_psf_model.pth` contains model weights and learned physical anisotropic scale factors (`base_sigma_x`, `base_sigma_y`, `base_sigma`) along with validation loss logs. The optimizer state was not serialized in this initial release checkpoint. Modern training via `train.py` now archives `optimizer_state_dict`, `scheduler_state_dict`, and execution hyperparameters.

### 2. `student_psf_model.pth` (Distilled Student Network)
- **Model Architecture**: `CompactStudentPSFNet` (6 inputs -> 16 -> 16 -> 1 Sigmoid output).
- **Parameters**: 401 learnable parameters (weights: $6\times 16 + 16 = 112$, $16\times 16 + 16 = 272$, $16\times 1 + 1 = 17$, total 401).
- **Distillation Source**: Distilled from the teacher network (`best_psf_model.pth`) over a structured $10,086$-point excitation-coordinate grid.

### 3. `hierarchical_empirical_params.json` (Variant C Closed-Form Formulation)
- **Representation**: 13 floating-point ALU scalar coefficients without any neural layers or lookup textures.
- **Distillation Algorithm**: Levenberg-Marquardt nonlinear least squares (`scipy.optimize.least_squares`) fitting to the teacher network's radiance response manifold.
- **Verification**: Evaluated across the 8 independent test scenes (I1--I8) in RAW and prefiltered domains.

### 4. `four_tier_benchmark.json` & `sc_ablation_results.json`
- Stores consolidated ablation statistics across variants A--D (weights, textures, PSNR, SSIM, CIEDE2000 $\Delta E_{00}$).
