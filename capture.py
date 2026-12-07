# 模块名称: capture.py
# 功能描述: 显微光学成像传感器数据采集与局部拓扑激发控制框架
# 核心技术: 空间六边形交错拓扑生成、多帧时域峰值融合与多线程异步 I/O 持久化

import cv2
import numpy as np
import os
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(BASE_DIR, "dataset")
WIDTH = 1920
HEIGHT = 1080

# 屏幕中心空间物理坐标
POS_X = 425
POS_Y = 225

# 逻辑像素几何拓扑基元尺寸 (紧密拼接无隙结构)
BLOCK_W = 4                             # 逻辑像素水平跨度
BLOCK_H = 4                             # 逻辑像素垂直跨度

# 局部 7 像素宏观拓扑几何位移 (中心基元 P0 与 6 个邻域基元 P1~P6)
HEX_OFFSETS = [
    ( 0, 0),                            # P0: 核心激发源
    ( BLOCK_W, 0),                      # P1: 右侧邻域
    ( BLOCK_W//2, BLOCK_H),             # P2: 右下邻域
    (-BLOCK_W//2, BLOCK_H),             # P3: 左下邻域
    (-BLOCK_W, 0),                      # P4: 左侧邻域
    (-BLOCK_W//2,-BLOCK_H),             # P5: 左上邻域
    ( BLOCK_W//2,-BLOCK_H),             # P6: 右上邻域
]

# 实验采集控制参数
TOTAL_FRAMES = 65536
WAIT_MS = 50
CAPTURE_FRAMES = 3
CALIB_DOT_OFFSET = 5                   # 几何标定锚点相对于中心的空间距离


def prepare_dataset():
    """
    准备当前数据集的统一输出目录。

    采集结果直接写入 ``dataset/images``，与标定和预处理脚本使用的
    最终数据布局一致。
    """
    os.makedirs(DATASET_ROOT, exist_ok=True)
    os.makedirs(os.path.join(DATASET_ROOT, "images"), exist_ok=True)
    return DATASET_ROOT


def draw_calib_dots(canvas):
    """
    在显示视口上绘制 4 个标准空间几何标定锚点
    """
    # Top-Left
    cv2.rectangle(canvas,
                  (POS_X - CALIB_DOT_OFFSET, POS_Y - CALIB_DOT_OFFSET),
                  (POS_X - CALIB_DOT_OFFSET + 3, POS_Y - CALIB_DOT_OFFSET + 3),
                  (255, 255, 255), -1)
    # Top-Right
    cv2.rectangle(canvas,
                  (POS_X + CALIB_DOT_OFFSET, POS_Y - CALIB_DOT_OFFSET),
                  (POS_X + CALIB_DOT_OFFSET + 3, POS_Y - CALIB_DOT_OFFSET + 3),
                  (255, 255, 255), -1)
    # Bottom-Left
    cv2.rectangle(canvas,
                  (POS_X - CALIB_DOT_OFFSET, POS_Y + CALIB_DOT_OFFSET),
                  (POS_X - CALIB_DOT_OFFSET + 3, POS_Y + CALIB_DOT_OFFSET + 3),
                  (255, 255, 255), -1)
    # Bottom-Right
    cv2.rectangle(canvas,
                  (POS_X + CALIB_DOT_OFFSET, POS_Y + CALIB_DOT_OFFSET),
                  (POS_X + CALIB_DOT_OFFSET + 3, POS_Y + CALIB_DOT_OFFSET + 3),
                  (255, 255, 255), -1)


def draw_hex_pixels(canvas, rgbs):
    """
    在视口画布上光栅化 7 个无缝咬合的几何激发基元
    """
    for i, (ox, oy) in enumerate(HEX_OFFSETS):
        r_val, g_val, b_val = int(rgbs[i][0]), int(rgbs[i][1]), int(rgbs[i][2])
        x1 = POS_X + ox
        y1 = POS_Y + oy
        x2 = x1 + BLOCK_W - 1
        y2 = y1 + BLOCK_H - 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (b_val, g_val, r_val), -1)


# 主采集控制流程

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

win = "CRT_Viewport"
cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

# 视口初始化与标定预览
preview_canvas = np.zeros((600, 800, 3), dtype=np.uint8)
draw_calib_dots(preview_canvas)
cv2.imshow(win, preview_canvas)
cv2.waitKey(500)

cap.set(cv2.CAP_PROP_SETTINGS, 1)

# 传感器预热与交互触发
while True:
    ret, frame = cap.read()
    if not ret: continue
    cv2.imshow("Preview (Press SPACE to start)", frame)
    if cv2.waitKey(1) == 32:
        break
cv2.destroyWindow("Preview (Press SPACE to start)")

print(f"  显微光学数据采集系统启动. 激发中心物理坐标: ({POS_X}, {POS_Y})")
SESSION_DIR = prepare_dataset()
IMG_DIR = os.path.join(SESSION_DIR, "images")

# 采集标准几何标定参考帧
canvas = np.zeros((600, 800, 3), dtype=np.uint8)
draw_calib_dots(canvas)
cv2.imshow(win, canvas)
cv2.waitKey(500)

for _ in range(5): cap.read()
calib_frames = []
for _ in range(5):
    ret, frame = cap.read()
    if ret: calib_frames.append(frame)

if calib_frames:
    calib = np.max(calib_frames, axis=0)
    cv2.imwrite(os.path.join(SESSION_DIR, "calibration.png"), calib)

import json

# 伪随机序列发生器初始化与采集元数据归档 (记录确定性随机种子与硬件参数)
env_seed = os.environ.get("CRT_CAPTURE_SEED")
seed = int(env_seed) if env_seed is not None else 42
rng = np.random.default_rng(seed)

meta = {
    "seed": seed,
    "timestamp": datetime.now().isoformat(),
    "pos_x": POS_X,
    "pos_y": POS_Y,
    "total_frames": TOTAL_FRAMES,
    "wait_ms": WAIT_MS,
    "capture_frames": CAPTURE_FRAMES,
    "hex_offsets": HEX_OFFSETS,
}
meta_path = os.path.join(SESSION_DIR, "capture_metadata.json")
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print(f"  [Init] 伪随机序列生成器已配置 (Seed: {seed})，采集元数据已持久化至: {meta_path}")

executor = ThreadPoolExecutor(max_workers=4)

# 零激发基底过渡
canvas.fill(0)
cv2.imshow(win, canvas)
cv2.waitKey(1000)
for _ in range(10): cap.read()

# 主数据采集迭代循环
drop_count = 0
for idx in range(TOTAL_FRAMES):
    # 生成 7 个独立驱动基元的伪随机 RGB 特征向量
    random_rgbs = rng.integers(0, 256, size=(7, 3))

    canvas.fill(0)
    draw_hex_pixels(canvas, random_rgbs)
    cv2.imshow(win, canvas)

    key = cv2.waitKey(WAIT_MS)
    if key == 27:
        print("\n[INFO] 接收到中断信号，终止采集流程.")
        break

    # 丢弃历史缓存帧
    ret, _ = cap.read()
    if not ret:
        drop_count += 1
        if drop_count >= 10:
            print(f"\n[ERROR] 成像传感器连续 {drop_count} 帧超时无响应，采集异常终止！")
            break
        continue

    # 多帧时域采样与最大值融合
    frames = []
    for _ in range(CAPTURE_FRAMES):
        ret, frame = cap.read()
        if ret: frames.append(frame)

    if frames:
        drop_count = 0
        merged = np.max(frames, axis=0)

        # 结构化命名特征编码
        parts = [f"p{i}_{random_rgbs[i][0]}_{random_rgbs[i][1]}_{random_rgbs[i][2]}" for i in range(7)]
        rgb_str = "_".join(parts)
        filename = f"{idx:05d}_{rgb_str}.png"

        # 分层子目录组织
        sub_dir = os.path.join(IMG_DIR, f"{idx // 1000:03d}")
        if not os.path.exists(sub_dir):
            os.makedirs(sub_dir)
        save_path = os.path.join(sub_dir, filename)

        executor.submit(cv2.imwrite, save_path, merged)

        if (idx + 1) % 500 == 0:
            print(f"[PROGRESS] 采集进度: {idx+1}/{TOTAL_FRAMES} (当前样本: {filename})")
    else:
        drop_count += 1
        if drop_count >= 10:
            print(f"\n[ERROR] 成像传感器连续 {drop_count} 帧超时无响应，采集异常终止！")
            break

executor.shutdown(wait=True)
cap.release()
cv2.destroyAllWindows()
print(f"\n[DONE] 实验数据采集完成. 样本已持久化至: {SESSION_DIR}")
