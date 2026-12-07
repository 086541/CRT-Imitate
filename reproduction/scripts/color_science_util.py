"""
color_science_util.py
Unified color science calculations for CIEDE2000 and CIE76 (ISO/CIE 11664-6:2014, Sharma et al. 2005).
"""

import numpy as np
import cv2

def srgb_to_linear(srgb):
    """sRGB EOTF 逆电光转换函数 (IEC 61966-2-1), 输入范围 [0, 1]"""
    srgb = np.asarray(srgb, dtype=np.float64)
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(lin):
    """线性 RGB 转 sRGB OETF, 输入范围 [0, 1]"""
    lin = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)

def linear_to_xyz(lin):
    """线性 sRGB 转 CIE 1931 XYZ (D65 标准照明体, 归一化 Y_n=1.0)"""
    lin = np.asarray(lin, dtype=np.float64)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ], dtype=np.float64)
    return np.tensordot(lin, M.T, axes=1)

def xyz_to_lab(xyz):
    """CIE 1931 XYZ 转 CIE 1976 L*a*b* (D65: Xn=0.95047, Yn=1.00000, Zn=1.08883)"""
    xyz = np.asarray(xyz, dtype=np.float64)
    Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    xr = xyz[..., 0] / Xn
    yr = xyz[..., 1] / Yn
    zr = xyz[..., 2] / Zn
    
    eps = (6.0 / 29.0) ** 3  # ~0.008856
    kappa = (29.0 / 3.0) ** 3 # ~903.3
    
    fx = np.where(xr > eps, xr ** (1.0 / 3.0), (kappa * xr + 16.0) / 116.0)
    fy = np.where(yr > eps, yr ** (1.0 / 3.0), (kappa * yr + 16.0) / 116.0)
    fz = np.where(zr > eps, zr ** (1.0 / 3.0), (kappa * zr + 16.0) / 116.0)
    
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)

def bgr_to_lab(bgr):
    """Convert BGR image [0, 255] uint8 or float to float CIE 1976 Lab (D65) via IEC 61966-2-1 linear sRGB."""
    rgb = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    lin = srgb_to_linear(rgb)
    xyz = linear_to_xyz(lin)
    return xyz_to_lab(xyz)

def ciede2000(lab1, lab2, k_L=1.0, k_C=1.0, k_H=1.0):
    """
    ISO/CIE 11664-6:2014 CIEDE2000 色差计算公式 (Sharma et al., 2005 实现)
    输入两个 CIE Lab 向量或数组 (..., 3)
    返回 CIEDE2000 色差 ΔE00
    """
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    
    L_bar_prime = 0.5 * (L1 + L2)
    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    C_bar = 0.5 * (C1 + C2)
    
    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7 + 1e-15)))
    
    a1_prime = (1.0 + G) * a1
    a2_prime = (1.0 + G) * a2
    
    C1_prime = np.sqrt(a1_prime**2 + b1**2)
    C2_prime = np.sqrt(a2_prime**2 + b2**2)
    C_bar_prime = 0.5 * (C1_prime + C2_prime)
    
    h1_prime = np.degrees(np.arctan2(b1, a1_prime)) % 360.0
    h2_prime = np.degrees(np.arctan2(b2, a2_prime)) % 360.0
    
    diff_h = h2_prime - h1_prime
    abs_diff_h = np.abs(diff_h)
    
    delta_h_prime = np.where(
        C1_prime * C2_prime == 0.0,
        0.0,
        np.where(
            abs_diff_h <= 180.0,
            diff_h,
            np.where(diff_h > 180.0, diff_h - 360.0, diff_h + 360.0)
        )
    )
    
    delta_H_prime = 2.0 * np.sqrt(C1_prime * C2_prime) * np.sin(np.radians(0.5 * delta_h_prime))
    
    sum_h = h1_prime + h2_prime
    h_bar_prime = np.where(
        C1_prime * C2_prime == 0.0,
        sum_h,
        np.where(
            abs_diff_h <= 180.0,
            0.5 * sum_h,
            np.where(sum_h < 360.0, 0.5 * (sum_h + 360.0), 0.5 * (sum_h - 360.0))
        )
    )
    
    T = (1.0 
         - 0.17 * np.cos(np.radians(h_bar_prime - 30.0))
         + 0.24 * np.cos(np.radians(2.0 * h_bar_prime))
         + 0.32 * np.cos(np.radians(3.0 * h_bar_prime + 6.0))
         - 0.20 * np.cos(np.radians(4.0 * h_bar_prime - 63.0)))
         
    delta_theta = 30.0 * np.exp(-((h_bar_prime - 275.0) / 25.0)**2)
    C_bar_prime7 = C_bar_prime**7
    R_C = 2.0 * np.sqrt(C_bar_prime7 / (C_bar_prime7 + 25.0**7 + 1e-15))
    
    L_term = (L_bar_prime - 50.0)**2
    S_L = 1.0 + (0.015 * L_term) / np.sqrt(20.0 + L_term)
    S_C = 1.0 + 0.045 * C_bar_prime
    S_H = 1.0 + 0.015 * C_bar_prime * T
    
    R_T = -np.sin(np.radians(2.0 * delta_theta)) * R_C
    
    delta_L_prime = L2 - L1
    delta_C_prime = C2_prime - C1_prime
    
    term_L = delta_L_prime / (k_L * S_L)
    term_C = delta_C_prime / (k_C * S_C)
    term_H = delta_H_prime / (k_H * S_H)
    
    dE2 = term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H
    return np.sqrt(np.maximum(dE2, 0.0))

def calc_image_ciede2000(bgr1, bgr2):
    """Calculates mean CIEDE2000 color difference across two BGR images."""
    lab1 = bgr_to_lab(bgr1)
    lab2 = bgr_to_lab(bgr2)
    return float(np.mean(ciede2000(lab1, lab2)))

def calc_image_delta_e76(bgr1, bgr2):
    """Calculates mean CIE76 Euclidean color difference sqrt(dL^2 + da^2 + db^2) across two BGR images."""
    lab1 = bgr_to_lab(bgr1)
    lab2 = bgr_to_lab(bgr2)
    return float(np.mean(np.sqrt(np.sum((lab1 - lab2) ** 2, axis=-1))))

def verify_sharma_standard_pair():
    """Verifies against Sharma et al. (2005) standard test pair 1."""
    p1_lab1 = np.array([50.0, 2.6772, -79.7751])
    p1_lab2 = np.array([50.0, 0.0, -82.7485])
    val = float(ciede2000(p1_lab1, p1_lab2))
    assert abs(val - 2.0425) < 0.0005, f"Sharma test pair 1 verification failed: {val} != 2.0425"
    return True

if __name__ == "__main__":
    verify_sharma_standard_pair()
    print("Sharma 2005 standard color pair verification PASSED: 2.04246")
