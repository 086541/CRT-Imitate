# Append Object B evaluation to diagnose_precision.py
import numpy as np
import os

def evaluate_object_b(weights, decoded_8bit, decoded_16bit):
    rgb = np.stack(np.meshgrid(*([np.linspace(0, 1, 5)] * 3), indexing='ij'), -1).reshape(-1, 3)
    coords = np.stack(np.meshgrid(np.linspace(-0.2, 0.2, 9), np.linspace(-1, 1, 17), indexing='ij'), -1).reshape(-1, 2)
    c = np.repeat(rgb, len(coords), axis=0)
    d = np.tile(coords, (len(rgb), 1))
    features = np.c_[c, d, (d * d).sum(axis=1)]
    
    def forward(params, approx_gelu=True):
        x = features
        for layer in [0, 2]:
            x = x @ params[f'net.{layer}.weight'].T + params[f'net.{layer}.bias']
            x = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
        x = x @ params['net.4.weight'].T + params['net.4.bias']
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10.0, 10.0)))
        
    out_fp = forward(weights)
    out_8bit = forward(decoded_8bit)
    out_16bit = forward(decoded_16bit)
    
    luma = c @ np.array([0.299, 0.587, 0.114])
    sx_train = float(np.clip(weights['base_sigma_x'], 0.28, 0.55))
    sy_train = np.clip(float(weights['base_sigma_y']) + 0.18 * luma ** 0.55, 0.24, 0.65)
    training_single = np.exp(-0.5 * ((d[:, 0] / sx_train) ** 2 + (d[:, 1] / sy_train) ** 2)) * (0.35 + 0.65 * out_fp.mean(axis=1))
    
    def stats(target, pred):
        diff = np.abs(target - pred)
        return {
            "MAE": float(np.mean(diff)),
            "P95": float(np.quantile(diff, 0.95)),
            "Max": float(np.max(diff))
        }

    print("\n" + "=" * 80)
    print("OBJECT B: STRUCTURAL DISCREPANCY (DEPLOYED MODEL vs TRAINING SINGLE EMITTER)")
    print("  Note: Evaluates effect of area normalization & off-axis defocussing against training beam")
    print("=" * 80)
    print(f"{'Location & Mode':<30} | {'MAE':<12} | {'P95 AE':<12} | {'Max AE':<12}")
    print("-" * 75)
    
    for label, qx, qy in [('Center (q=0,0)', 0, 0), ('Corner (q=1,1)', 1, 1)]:
        dx_sigma = np.clip(0.55 * (1.0 + 0.12 * qx * qx), 0.30, 0.90)
        dy_sigma = np.clip((0.4932 + 0.18 * luma ** 0.55) * (1.0 + 0.08 * qy * qy), 0.30, 0.90)
        area_norm = (0.55 * 0.4932) / (dx_sigma * dy_sigma)
        base_gauss = np.exp(-0.5 * ((d[:, 0] / dx_sigma) ** 2 + (d[:, 1] / dy_sigma) ** 2))
        
        # 8-bit deployed
        trans_8bit = base_gauss * area_norm * (0.35 + 0.65 * out_8bit.mean(axis=1))
        s_8 = stats(c * training_single[:, None], c * trans_8bit[:, None])
        
        # 16-bit deployed
        trans_16bit = base_gauss * area_norm * (0.35 + 0.65 * out_16bit.mean(axis=1))
        s_16 = stats(c * training_single[:, None], c * trans_16bit[:, None])
        
        # FP32 deployed (ideal structure difference without quantization)
        trans_fp = base_gauss * area_norm * (0.35 + 0.65 * out_fp.mean(axis=1))
        s_fp = stats(c * training_single[:, None], c * trans_fp[:, None])
        
        print(f"{label + ' [8-bit Old]':<30} | {s_8['MAE']:<12.6f} | {s_8['P95']:<12.6f} | {s_8['Max']:<12.6f}")
        print(f"{label + ' [16-bit New]':<30} | {s_16['MAE']:<12.6f} | {s_16['P95']:<12.6f} | {s_16['Max']:<12.6f}")
        print(f"{label + ' [FP32 Ideal Deploy]':<30} | {s_fp['MAE']:<12.6f} | {s_fp['P95']:<12.6f} | {s_fp['Max']:<12.6f}")
        print("-" * 75)
    print("=" * 80)

if __name__ == '__main__':
    from diagnose_precision import NPZ_PATH, OLD_PNG, decode_8bit_old, pack_16bit_weights, decode_16bit_texture
    import cv2
    weights = np.load(NPZ_PATH)
    tex_8bit = cv2.imread(OLD_PNG, cv2.IMREAD_UNCHANGED)
    decoded_8bit = decode_8bit_old(tex_8bit)
    tex_16bit = pack_16bit_weights(weights)
    decoded_16bit = decode_16bit_texture(tex_16bit)
    evaluate_object_b(weights, decoded_8bit, decoded_16bit)
