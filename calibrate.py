# 模块名称: calibrate.py
# 功能描述: 显微光学成像系统几何畸变校准与空间单应性标定框架
# 核心技术: 透视单应性变换 (Planar Homography Estimation) 与亚像素拓扑对齐

import cv2
import numpy as np
import os
import glob
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset")
CALIB_IMG = os.path.join(DATASET_ROOT, "calibration.png")

# 标定空间标准化正方形分辨率 (10 逻辑像素跨度 -> 160 亚像素空间)
WARP_SIZE = 160

# 核心受激区域 P0 空间几何切片边界 [48:112, 48:112] (对应 64x64 连续物理辐射区)
P0_Y1, P0_Y2 = 48, 112
P0_X1, P0_X2 = 48, 112

# 局部六边形拓扑 7 个逻辑像素基元在 160x160 坐标系下的理论中心坐标
HEX_CENTERS_160 = {
    "P0": (80, 80),    # 中心基元
    "P1": (144, 80),   # 右侧基元 (+4 逻辑像素 -> +64 亚像素)
    "P2": (112, 144),  # 右下基元 (+2, +4 逻辑像素 -> +32, +64 亚像素)
    "P3": (48, 144),   # 左下基元 (-2, +4 逻辑像素 -> -32, +64 亚像素)
    "P4": (16, 80),    # 左侧基元 (-4 逻辑像素 -> -64 亚像素)
    "P5": (48, 16),    # 左上基元 (-2, -4 逻辑像素 -> -32, -64 亚像素)
    "P6": (112, 16),   # 右上基元 (+2, -4 逻辑像素 -> +32, -64 亚像素)
}


def order_points(pts):
    """
    将空间 4 个角点按 [左上 (TL), 右上 (TR), 右下 (BR), 左下 (BL)] 顺序规范化排列
    """
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]       # Top-Left
    rect[2] = pts[np.argmax(s)]       # Bottom-Right
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]    # Top-Right
    rect[3] = pts[np.argmax(diff)]    # Bottom-Left
    return rect


def main():
    show_gui = "--show" in sys.argv
    print("  计算光学几何标定系统: 显微成像透视单应性变换矩阵求解")
    
    if not os.path.exists(CALIB_IMG):
        print(f"[ERROR] 未检测到标定参考图谱: {CALIB_IMG}")
        return
        
    print(f"[INFO] 读取标定图谱: {CALIB_IMG}")
    calib = cv2.imread(CALIB_IMG)
    if calib is None:
        print("[ERROR] 图像加载失败，终止标定流程.")
        return
    
    gray = cv2.cvtColor(calib, cv2.COLOR_BGR2GRAY)
    
    # 1. 照度二值化分割 (标定基准特征提取)
    _, thresh = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
    
    # 2. 形态学闭运算消除微观荧光条间隙暗纹
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 3. 轮廓提取与质心空间定位
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    centers = []
    for c in contours:
        if cv2.contourArea(c) > 100:  # 面积阈值过滤噪点
            M = cv2.moments(c)
            if M["m00"] != 0:
                cX = M["m10"] / M["m00"]
                cY = M["m01"] / M["m00"]
                centers.append([cX, cY])
                
    if len(centers) != 4:
        print(f"[ERROR] 检测到候选标定特征点数 ({len(centers)}) 与理论预期 (4) 不符.")
        return
        
    src_pts = np.array(centers, dtype="float32")
    src_pts = order_points(src_pts)
    
    print("[INFO] 提取标定特征点物理坐标:")
    for i, name in enumerate(["左上 (TL)", "右上 (TR)", "右下 (BR)", "左下 (BL)"]):
        print(f"    - {name}: ({src_pts[i][0]:.2f}, {src_pts[i][1]:.2f})")
        
    # 保存标定源坐标
    out_npy = os.path.join(DATASET_ROOT, "calib_src_pts.npy")
    np.save(out_npy, src_pts)
    print(f"[INFO] 标定点坐标已持久化至: {out_npy}")
    
    # 4. 求解透视单应性变换矩阵 (Perspective Transformation Matrix H)
    dst_pts = np.array([
        [0, 0],
        [WARP_SIZE, 0],
        [WARP_SIZE, WARP_SIZE],
        [0, WARP_SIZE]
    ], dtype="float32")
    
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    h_npy = os.path.join(DATASET_ROOT, "homography.npy")
    np.save(h_npy, H)
    print(f"[INFO] 透视变换矩阵 H 已成功保存至: {h_npy}")
    
    # 5. 抽取样本进行单应性校正与连续切片验证
    samples = glob.glob(os.path.join(DATASET_ROOT, "images", "*", "*.png"))
    if samples:
        test_img_path = samples[0]
        print(f"[INFO] 抽取验证样张: {os.path.basename(test_img_path)}")
        sample_img = cv2.imread(test_img_path)
        
        # 透视校正重采样 (双三次插值)
        warped = cv2.warpPerspective(sample_img, H, (WARP_SIZE, WARP_SIZE), flags=cv2.INTER_CUBIC)
        
        # 提取核心区域 P0
        p0_crop_64 = warped[P0_Y1:P0_Y2, P0_X1:P0_X2]
        p0_crop_32 = cv2.resize(p0_crop_64, (32, 32), interpolation=cv2.INTER_AREA)
        
        warped_vis = warped.copy()
        cv2.rectangle(warped_vis, (P0_X1, P0_Y1), (P0_X2 - 1, P0_Y2 - 1), (0, 255, 0), 1)
        for name, (cx, cy) in HEX_CENTERS_160.items():
            cv2.circle(warped_vis, (cx, cy), 2, (0, 0, 255), -1)
            cv2.putText(warped_vis, name, (cx - 8, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)
            
        vis = calib.copy()
        for i, pt in enumerate(src_pts):
            cv2.circle(vis, (int(pt[0]), int(pt[1])), 6, (0, 0, 255), 2)
            cv2.putText(vis, str(i), (int(pt[0]) + 10, int(pt[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
        cv2.imwrite(os.path.join(DATASET_ROOT, "test_detected_points.png"), vis)
        cv2.imwrite(os.path.join(DATASET_ROOT, "test_warped_160.png"), warped_vis)
        cv2.imwrite(os.path.join(DATASET_ROOT, "test_p0_64.png"), p0_crop_64)
        cv2.imwrite(os.path.join(DATASET_ROOT, "test_p0_32.png"), p0_crop_32)
        
        print("[VALIDATION] 几何校准验证切片导出完毕:")
        print(f"    - 特征锚点检测图: {os.path.join(DATASET_ROOT, 'test_detected_points.png')}")
        print(f"    - 拓扑对齐校正图: {os.path.join(DATASET_ROOT, 'test_warped_160.png')}")
        print(f"    - 中心基元物理切片 (64x64): 均值={p0_crop_64.mean():.2f}, 峰值={p0_crop_64.max()}")
        print(f"    - 亚像素目标网格切片 (32x32): 均值={p0_crop_32.mean():.2f}, 峰值={p0_crop_32.max()}")
        
        if show_gui:
            cv2.imshow("Detected Points", vis)
            cv2.imshow("Warped 160x160 with Topology", warped_vis)
            cv2.imshow("P0 64x64", p0_crop_64)
            cv2.imshow("P0 32x32", p0_crop_32)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    print("\n[DONE] 空间单应性标定完成. 几何与邻域拓扑已严格对齐.")


if __name__ == "__main__":
    main()
