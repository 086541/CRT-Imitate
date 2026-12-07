# 模块名称: preprocess.py
# 功能描述: 显微成像数据集空间几何校准与亚像素辐射场切片预处理管线
# 核心技术: 透视单应性校正 (Homography)、暗电流偏置扣除与各向同性空间重采样

import cv2
import numpy as np
import os
import glob
import re
import time
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_ROOT, "images")
H_PATH = os.path.join(DATASET_ROOT, "homography.npy")
OUTPUT_NPZ = os.path.join(DATASET_ROOT, "crt_dataset_32x32.npz")

# 透视矫正空间分辨率 (4 个物理标定点跨度 10 逻辑像素 -> 160 亚像素空间，尺度因子 16x)
WARP_SIZE = 160

# 核心受激区域 P0 空间几何切片边界 [48:112, 48:112] (对应 64x64 连续物理辐射区)
CROP_Y1, CROP_Y2 = 48, 112
CROP_X1, CROP_X2 = 48, 112

# 离散化亚像素目标网格分辨率 (32x32 连续空间切片)
TARGET_SIZE = 32

# 显微成像传感器暗电流偏置校准值 (Dark Current Black Level Offset)
BLACK_LEVEL = 2.0

# 样本文件名激发特征解析正则表达式
FILENAME_REGEX = re.compile(r"p([0-6])_(\d+)_(\d+)_(\d+)")

def parse_filename_rgb(filename):
    """
    解析文件名中包含的局部六边形拓扑 7 个逻辑像素的 RGB 驱动电平
    """
    matches = FILENAME_REGEX.findall(filename)
    if len(matches) != 7:
        return None
    rgbs = np.zeros((7, 3), dtype=np.uint8)
    for p_idx, r, g, b in matches:
        rgbs[int(p_idx)] = [int(r), int(g), int(b)]
    return rgbs


def process_batch(file_paths, H):
    """
    多进程并行图像切片与辐射度校准工作单元
    """
    batch_x = []
    batch_y = []
    
    for path in file_paths:
        fname = os.path.basename(path)
        rgb_feat = parse_filename_rgb(fname)
        if rgb_feat is None:
            continue
            
        img = cv2.imread(path)
        if img is None:
            continue
            
        # 1. 应用透视单应性变换校正空间倾角与几何畸变 (双三次插值保留微观荧光结构)
        warped = cv2.warpPerspective(img, H, (WARP_SIZE, WARP_SIZE), flags=cv2.INTER_CUBIC)
        
        # 2. 提取核心受激区域 P0 的连续空间光场分布
        p0_bgr = warped[CROP_Y1:CROP_Y2, CROP_X1:CROP_X2].astype(np.float32)
        
        # 3. 传感器暗电流底噪扣除与线性动态范围拉伸
        p0_bgr = np.clip((p0_bgr - BLACK_LEVEL) * (255.0 / (255.0 - BLACK_LEVEL)), 0, 255)
        
        # 4. 色彩空间转换 (BGR -> RGB)
        p0_rgb = cv2.cvtColor(p0_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB)
        
        # 5. 面积积分能量守恒降采样至 32x32 目标亚像素网格 (INTER_AREA)
        if TARGET_SIZE != 64:
            p0_target = cv2.resize(p0_rgb, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        else:
            p0_target = p0_rgb
            
        batch_x.append(rgb_feat)
        batch_y.append(p0_target)
        
    if not batch_x:
        return None, None
        
    return np.array(batch_x, dtype=np.uint8), np.array(batch_y, dtype=np.uint8)


def worker_task(args):
    file_chunk, H = args
    return process_batch(file_chunk, H)


def main():
    print("  计算光学数据预处理管线: 空间单应性校正与亚像素切片构建")
    
    if not os.path.exists(H_PATH):
        print(f"[ERROR] 未检测到透视单应性变换矩阵: {H_PATH}")
        print("请先执行 calibrate.py 进行几何标定！")
        return
    H = np.load(H_PATH)
    print(f"[INFO] 成功载入单应性矩阵: {H_PATH}")
    
    print("[INFO] 正在检索原始显微成像数据集...")
    all_files = glob.glob(os.path.join(IMAGES_DIR, "*", "*.png"))
    all_files.sort()
    total_files = len(all_files)
    print(f"[INFO] 检索到有效显微图像样本: {total_files} 幅.")
    
    if total_files == 0:
        print("[ERROR] 样本集为空，终止处理.")
        return
        
    num_workers = max(1, cpu_count() - 2)
    chunk_size = 500
    chunks = [all_files[i:i + chunk_size] for i in range(0, total_files, chunk_size)]
    tasks = [(chunk, H) for chunk in chunks]
    
    print(f"[INFO] 启动 {num_workers} 个并行工作进程执行透视几何变换与能量守恒采样...")
    start_time = time.time()
    
    chunks_x = []
    chunks_y = []
    
    with Pool(num_workers) as pool:
        for b_x, b_y in tqdm(pool.imap(worker_task, tasks), total=len(tasks), desc="Processing"):
            if b_x is not None and b_y is not None:
                chunks_x.append(b_x)
                chunks_y.append(b_y)
                
    elapsed = time.time() - start_time
    print(f"\n[INFO] 空间切片与辐射度校准完成. 耗时: {elapsed:.2f} 秒")
    
    X_arr = np.concatenate(chunks_x, axis=0)          # (N, 7, 3)
    Y_arr = np.concatenate(chunks_y, axis=0)          # (N, 32, 32, 3)
    
    actual_samples = len(X_arr)
    print(f"[METRIC] 结构化样本总量: {actual_samples} (处理速率: {actual_samples/elapsed:.1f} 样本/秒)")
    print(f"[METRIC] 输入特征张量 X: {X_arr.shape}, 数值范围: [{X_arr.min()}, {X_arr.max()}], 内存占用: {X_arr.nbytes / 1024 / 1024:.2f} MB")
    print(f"[METRIC] 目标光场张量 Y: {Y_arr.shape}, 数值范围: [{Y_arr.min()}, {Y_arr.max()}], 内存占用: {Y_arr.nbytes / 1024 / 1024:.2f} MB")
    print(f"[METRIC] 全局辐射均值: {Y_arr.mean():.2f}")
    
    print(f"[INFO] 正在写入压缩数据集归档 -> {OUTPUT_NPZ} ...")
    np.savez_compressed(OUTPUT_NPZ, x=X_arr, y=Y_arr)
    
    file_size_mb = os.path.getsize(OUTPUT_NPZ) / 1024 / 1024
    print(f"[DONE] 结构化微观光场数据集封装完成. 文件大小: {file_size_mb:.2f} MB")


if __name__ == "__main__":
    main()
