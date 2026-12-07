# Dataset Directory

The compiled microscopy patch dataset (`crt_dataset_32x32.npz`, ~134.5 MB, 65,536 samples) and raw microscopy captures (`images/`, ~14.2 GiB) exceed GitHub's per-file repository limit and are excluded from Git tracking.

## Download

Download `crt_dataset_32x32.npz` from the [GitHub Releases](https://github.com/086541/CRT-Imitate/releases) page and place it at:

```text
dataset/crt_dataset_32x32.npz
```

### Integrity Check (SHA-256)

- `crt_dataset_32x32.npz`: `50de2e98214fe4459d8985494be30bd7bb993f96106bd00aa1c4864fdc897eea`

You can verify provenance and shader parameter binding with:

```bash
python reproduce_all_benchmarks.py --verify-shader-binding
```

## Included Lightweight Calibration Files

- `calib_src_pts.npy` — Camera-screen calibration source coordinates
- `homography.npy` — Perspective homography matrix
- `split_indices.npz` — Disjoint train/val/test split indices (`52,430 / 6,553 / 6,553`)
- `calibration.png` / `test_*.png` — Alignment verification previews
