#!/usr/bin/env python3
"""
generate_independent_stimuli.py - Generate 8 Independent Test Stimuli (I1-I8)
"""

import os
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw

SEED = 20260912
WIDTH = 320
HEIGHT = 240
OUTPUT_DIR = os.path.abspath("reproduction/data/stimuli")
MANIFEST_PATH = os.path.join(OUTPUT_DIR, "independent_stimuli_manifest.json")

def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def make_i1_grayscale_stairs() -> np.ndarray:
    """I1: 16-step top half, 32-step bottom half staircase."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Top half: 16 steps
    step_w_16 = WIDTH / 16.0
    for i in range(16):
        x0 = int(round(i * step_w_16))
        x1 = int(round((i + 1) * step_w_16))
        val = int(round(i * 255.0 / 15.0))
        img[0:HEIGHT//2, x0:x1] = val
    # Bottom half: 32 steps
    step_w_32 = WIDTH / 32.0
    for i in range(32):
        x0 = int(round(i * step_w_32))
        x1 = int(round((i + 1) * step_w_32))
        val = int(round(i * 255.0 / 31.0))
        img[HEIGHT//2:HEIGHT, x0:x1] = val
    return img

def make_i2_saturation_gamut() -> np.ndarray:
    """I2: Pure primary & secondary color patches and saturation ramps."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Top 120 rows: 6 pure primary/secondary patches (R, G, B, C, M, Y)
    colors = [
        [255, 0, 0],     # Red
        [0, 255, 0],     # Green
        [0, 0, 255],     # Blue
        [0, 255, 255],   # Cyan
        [255, 0, 255],   # Magenta
        [255, 255, 0],   # Yellow
    ]
    patch_w = WIDTH / 6.0
    for i, c in enumerate(colors):
        x0 = int(round(i * patch_w))
        x1 = int(round((i + 1) * patch_w))
        img[0:120, x0:x1] = c

    # Bottom 120 rows: 6 saturation ramp bars from neutral gray (128,128,128) to pure color
    for i, c in enumerate(colors):
        y0 = 120 + i * 20
        y1 = 120 + (i + 1) * 20
        target = np.array(c, dtype=np.float32)
        base = np.array([128.0, 128.0, 128.0], dtype=np.float32)
        t = np.linspace(0.0, 1.0, WIDTH, endpoint=True).reshape(1, WIDTH, 1)
        row_strip = (1.0 - t) * base + t * target
        img[y0:y1, :] = np.clip(row_strip, 0, 255).astype(np.uint8)
    return img

def make_i3_nyquist_grid() -> np.ndarray:
    """I3: 1-pixel alternating black/white grids (Nyquist frequency)."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Quadrant 1 (top-left): Horizontal 1-pixel lines (Nyquist scanlines)
    y_coords = np.arange(HEIGHT // 2)[:, None]
    h_lines = (y_coords % 2 == 0).astype(np.uint8) * 255
    img[0:HEIGHT//2, 0:WIDTH//2] = h_lines[..., None]

    # Quadrant 2 (top-right): Vertical 1-pixel lines
    x_coords = np.arange(WIDTH // 2)[None, :]
    v_lines = (x_coords % 2 == 0).astype(np.uint8) * 255
    img[0:HEIGHT//2, WIDTH//2:WIDTH] = v_lines[..., None]

    # Quadrant 3 (bottom-left): 1-pixel Checkerboard (diagonal 45° alternating)
    yb = np.arange(HEIGHT // 2)[:, None]
    xb = np.arange(WIDTH // 2)[None, :]
    chk = ((yb + xb) % 2 == 0).astype(np.uint8) * 255
    img[HEIGHT//2:HEIGHT, 0:WIDTH//2] = chk[..., None]

    # Quadrant 4 (bottom-right): Multi-frequency vertical chirps / bar zones
    zone_w = (WIDTH // 2) // 4
    for k, period in enumerate([2, 4, 6, 8]):
        x0 = WIDTH // 2 + k * zone_w
        x1 = WIDTH if k == 3 else WIDTH // 2 + (k + 1) * zone_w
        w_curr = x1 - x0
        chirp = ((np.arange(w_curr)[None, :] % period) < (period // 2)).astype(np.uint8) * 255
        img[HEIGHT//2:HEIGHT, x0:x1] = chirp[..., None]

    return img

def make_i4_impulse_points() -> np.ndarray:
    """I4: Sparse Dirac delta impulse white points on pure black."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    np.random.seed(SEED)
    # Uniform sparse grid + random jitter
    grid_rows = 6
    grid_cols = 8
    row_spacing = HEIGHT // (grid_rows + 1)
    col_spacing = WIDTH // (grid_cols + 1)

    for r in range(1, grid_rows + 1):
        for c in range(1, grid_cols + 1):
            y = r * row_spacing + int(np.random.randint(-3, 4))
            x = c * col_spacing + int(np.random.randint(-3, 4))
            y = np.clip(y, 2, HEIGHT - 3)
            x = np.clip(x, 2, WIDTH - 3)
            img[y, x] = [255, 255, 255]
    # Center isolated block
    img[HEIGHT//2-1:HEIGHT//2+1, WIDTH//2-1:WIDTH//2+1] = [255, 255, 255]
    return img

def make_i5_low_luminance_ramp() -> np.ndarray:
    """I5: Smooth low-luminance ramp [0.0, 0.2] (mapped to [0, 51] in 8-bit)."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Horizontal smooth ramp from 0 to 51
    ramp = np.linspace(0.0, 51.0, WIDTH, endpoint=True)
    # Add subtle non-linear power curve across vertical bands
    for y in range(HEIGHT):
        gamma = 1.0 + (y / float(HEIGHT)) * 1.5  # gamma from 1.0 to 2.5
        norm = ramp / 51.0
        val = np.round(np.power(norm, gamma) * 51.0).astype(np.uint8)
        img[y, :, 0] = val
        img[y, :, 1] = val
        img[y, :, 2] = val
    return img

def make_i6_full_color_ramps() -> np.ndarray:
    """I6: Full dynamic range continuous RGB ramps."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    band_h = HEIGHT // 4
    x_ramp = np.linspace(0, 255, WIDTH, endpoint=True).astype(np.uint8)

    # Red ramp
    img[0:band_h, :, 0] = x_ramp
    # Green ramp
    img[band_h:2*band_h, :, 1] = x_ramp
    # Blue ramp
    img[2*band_h:3*band_h, :, 2] = x_ramp
    # Neutral White ramp
    img[3*band_h:HEIGHT, :, :] = x_ramp[:, None]
    return img

def make_i7_diagonal_crosshatch() -> np.ndarray:
    """I7: Mixed-period diagonal crosshatch and slant patterns."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    y, x = np.ogrid[:HEIGHT, :WIDTH]
    
    # Diagonal 45-degree grating
    diag1 = ((x + y) % 6 < 2).astype(np.uint8) * 255
    # Diagonal -45-degree grating
    diag2 = ((x - y) % 6 < 2).astype(np.uint8) * 255
    
    # Left half: 45 degree, Right half: Crosshatch
    img[:, 0:WIDTH//2, :] = diag1[:, 0:WIDTH//2, None]
    cross = np.maximum(diag1[:, WIDTH//2:], diag2[:, WIDTH//2:])
    img[:, WIDTH//2:, :] = cross[..., None]
    return img

def make_i8_synthetic_text_ui() -> np.ndarray:
    """I8: Retro 8-bit / 16-bit UI glyphs and window borders."""
    img = Image.new("RGB", (WIDTH, HEIGHT), color=(16, 24, 48))
    draw = ImageDraw.Draw(img)

    # Outer border
    draw.rectangle([4, 4, WIDTH - 5, HEIGHT - 5], outline=(180, 190, 220), width=2)
    # Header title bar
    draw.rectangle([6, 6, WIDTH - 7, 26], fill=(40, 70, 140))
    # Sub-boxes
    draw.rectangle([12, 34, WIDTH // 2 - 6, HEIGHT - 14], outline=(100, 140, 200), width=1)
    draw.rectangle([WIDTH // 2 + 6, 34, WIDTH - 14, HEIGHT - 14], outline=(100, 140, 200), width=1)

    # Synthetic pixel-art UI text and icons
    for row in range(12):
        y = 42 + row * 14
        # Left column bars / glyph proxy
        w_bar = (row * 37 + 53) % 110 + 20
        draw.rectangle([20, y, 20 + w_bar, y + 8], fill=(220, 220, 160) if row % 2 == 0 else (240, 240, 240))

        # Right column status dots and sliders
        draw.ellipse([WIDTH // 2 + 16, y, WIDTH // 2 + 24, y + 8], fill=(80, 230, 80) if row % 3 != 0 else (240, 60, 60))
        draw.line([WIDTH // 2 + 32, y + 4, WIDTH - 24, y + 4], fill=(120, 140, 180), width=2)
        pos = WIDTH // 2 + 32 + ((row * 41) % (WIDTH - 24 - (WIDTH // 2 + 32)))
        draw.rectangle([pos - 3, y + 1, pos + 3, y + 7], fill=(255, 255, 255))

    return np.array(img, dtype=np.uint8)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stimuli_generators = {
        "I1_Grayscale_Stairs.png": make_i1_grayscale_stairs,
        "I2_Saturation_Gamut.png": make_i2_saturation_gamut,
        "I3_Nyquist_Grid.png": make_i3_nyquist_grid,
        "I4_Impulse_Points.png": make_i4_impulse_points,
        "I5_Low_Luminance_Ramp.png": make_i5_low_luminance_ramp,
        "I6_Full_Color_Ramps.png": make_i6_full_color_ramps,
        "I7_Diagonal_Crosshatch.png": make_i7_diagonal_crosshatch,
        "I8_Synthetic_Text_UI.png": make_i8_synthetic_text_ui,
    }

    manifest_data = {
        "generator_script": os.path.basename(__file__),
        "seed": SEED,
        "resolution": [WIDTH, HEIGHT],
        "format": "sRGB 24-bit PNG",
        "description": "8 independent programmatic test stimuli generated for Stage 2 generalization audit.",
        "epistemological_claim": "These stimuli test procedural reference consistency across unseen programmatic patterns. They do NOT constitute physical CRT hardware ground truth.",
        "stimuli": {}
    }

    print(f"[Stage 2] Generating 8 independent stimuli (seed={SEED})...")
    for filename, gen_func in stimuli_generators.items():
        arr = gen_func()
        assert arr.shape == (HEIGHT, WIDTH, 3), f"Shape mismatch for {filename}: {arr.shape}"
        assert arr.dtype == np.uint8, f"Dtype mismatch for {filename}: {arr.dtype}"
        filepath = os.path.join(OUTPUT_DIR, filename)
        img = Image.fromarray(arr)
        img.save(filepath, format="PNG", optimize=True)
        h = sha256_file(filepath)
        manifest_data["stimuli"][filename] = {
            "sha256": h,
            "bytes": os.path.getsize(filepath),
            "dimensions": [WIDTH, HEIGHT]
        }
        print(f"  -> Generated {filename} | SHA-256: {h[:16]}... ({os.path.getsize(filepath)} bytes)")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2, ensure_ascii=False)
    print(f"[Stage 2] Saved manifest to {MANIFEST_PATH}")

if __name__ == "__main__":
    main()
