"""
Module: export_weights_16bit.py
Purpose: Exports NumPy crt_psf_weights.npz to 128x64 RGBA8 texture with high-byte/low-byte 16-bit precision.
"""
import os
import numpy as np
from PIL import Image

def export_16bit_texture():
    ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    npz_path = os.path.join(ROOT, "checkpoints", "crt_psf_weights.npz")
    out_png = os.path.join(ROOT, "shaders", "neural_weights_16bit.png")
    
    npz = np.load(npz_path)
    tex = np.zeros((64, 128, 4), dtype=np.uint8)
    
    def quantize_to_u16(arr):
        norm = np.clip((arr + 8.5) / 17.0 * 65535.0, 0, 65535)
        return np.round(norm).astype(np.uint16)
        
    # 1. net.0.weight: (64, 6)
    w0_u16 = quantize_to_u16(npz['net.0.weight'])
    for i in range(64):
        tex[i, 16] = np.pad((w0_u16[i, :4] >> 8).astype(np.uint8), (0, 0))
        tex[i, 16 + 64] = np.pad((w0_u16[i, :4] & 0xFF).astype(np.uint8), (0, 0))
        tex[i, 17] = np.pad((w0_u16[i, 4:6] >> 8).astype(np.uint8), (0, 2))
        tex[i, 17 + 64] = np.pad((w0_u16[i, 4:6] & 0xFF).astype(np.uint8), (0, 2))
        
    # 2. net.0.bias: (64,)
    b0_u16 = quantize_to_u16(npz['net.0.bias'])
    for i in range(16):
        tex[3, 18 + i] = (b0_u16[i*4:(i+1)*4] >> 8).astype(np.uint8)
        tex[3, 18 + i + 64] = (b0_u16[i*4:(i+1)*4] & 0xFF).astype(np.uint8)
        
    # 3. net.2.weight: (64, 64)
    w2_u16 = quantize_to_u16(npz['net.2.weight'])
    for i in range(64):
        for k in range(16):
            tex[i, k] = (w2_u16[i, k*4:(k+1)*4] >> 8).astype(np.uint8)
            tex[i, k + 64] = (w2_u16[i, k*4:(k+1)*4] & 0xFF).astype(np.uint8)
            
    # 4. net.2.bias: (64,)
    b2_u16 = quantize_to_u16(npz['net.2.bias'])
    for i in range(16):
        tex[4, 18 + i] = (b2_u16[i*4:(i+1)*4] >> 8).astype(np.uint8)
        tex[4, 18 + i + 64] = (b2_u16[i*4:(i+1)*4] & 0xFF).astype(np.uint8)
        
    # 5. net.4.weight: (3, 64)
    w4_u16 = quantize_to_u16(npz['net.4.weight'])
    for i in range(3):
        for k in range(16):
            tex[i, 18 + k] = (w4_u16[i, k*4:(k+1)*4] >> 8).astype(np.uint8)
            tex[i, 18 + k + 64] = (w4_u16[i, k*4:(k+1)*4] & 0xFF).astype(np.uint8)
            
    # 6. net.4.bias: (3,)
    b4_u16 = quantize_to_u16(npz['net.4.bias'])
    tex[5, 18] = np.pad((b4_u16 >> 8).astype(np.uint8), (0, 1))
    tex[5, 18 + 64] = np.pad((b4_u16 & 0xFF).astype(np.uint8), (0, 1))
    
    img = Image.fromarray(tex, mode="RGBA")
    img.save(out_png)
    print(f"[Export] Saved 16-bit packed neural weights texture to: {out_png}")
    print(f"  Dimensions: {img.size[0]}x{img.size[1]} ({tex.nbytes / 1024:.1f} KiB)")

if __name__ == "__main__":
    export_16bit_texture()
