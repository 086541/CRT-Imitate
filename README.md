# CRT-Imitate

[简体中文](README.md) | [English](README.en.md)

> **投稿目标**：*The Visual Computer*（TVC，Springer），2026-11-04 投稿  
> **论文题目**：*Two-Stage Real-Time CRT Simulation via a Neural-Prior-Guided Analytical PSF*  
> **中文题目**：*基于神经先验引导解析点扩散函数的两阶段实时 CRT 显示模拟*

真实显像管（CRT）物理采样驱动的神经点扩散函数（PSF）先验、分层经验解析公式与高保真超低开销实时着色器实现。

---

## 环境安装与数据集准备

### 1. 安装 Python 依赖（Python 3.10+）

```bash
git clone https://github.com/086541/CRT-Imitate.git
cd CRT-Imitate
pip install -r requirements.txt
```

> 如需在 GPU 上重新训练 Teacher / Student 神经网络，请安装对应 CUDA 版本的 PyTorch。仅运行实时着色器或在 ModernGL 离线评测，使用默认依赖即可。

### 2. 下载训练数据集（可选，用于重训或哈希校验）

完整显微采样数据集 `crt_dataset_32x32.npz`（134.5 MB，65,536 个采样 patch）因超出 GitHub 单文件 100 MB 限制，未直接纳入 Git 版本库。如需重新训练或运行 `--verify-shader-binding` 全量 SHA-256 校验，请从 [GitHub Releases](https://github.com/086541/CRT-Imitate/releases) 下载并放置于：

```text
dataset/crt_dataset_32x32.npz
```

---

## 实时着色器使用（RetroArch / ShaderGlass）

仓库中的 [`shaders/`](shaders/) 目录提供 4 组可直接导入 RetroArch 或 [ShaderGlass](https://github.com/mausimus/ShaderGlass) 使用的 Slang 着色器预设：

- `shaders/crt-hierarchical-downsampled.slangp`（**Variant C，论文推荐主推方案**：0 权重纹理、纯 ALU 分层解析公式）
- `shaders/crt-neural-downsampled-16bit.slangp`（Variant A：16-bit 打包权重纹理神经着色器）
- `shaders/crt-neural-downsampled.slangp`（Variant B：8-bit 权重纹理神经着色器）
- `shaders/crt-analytical-downsampled.slangp`（Variant D：固定增益消融基线着色器）

在 RetroArch（Vulkan / GLCore 驱动）或 ShaderGlass 中加载任意 `.slangp` 预设即可实时运行（Windows 桌面覆盖可从 ShaderGlass 官方仓库下载客户端后点击 `Shader -> Import custom` 导入）。

---

## 离线训练与知识蒸馏流程

1. `calibrate.py` / `capture.py` / `preprocess.py`：桌面显微相机单应性标定、屏幕六边形激励点采样与对齐预处理；
2. `train.py`：训练 Teacher 神经 PSF 模型（`CRTDynamicPSFNet`，4,803 参数，输出至 `checkpoints/best_psf_model.pth`）；
3. `student.py`：蒸馏至轻量 Student 网络（`CompactStudentPSFNet`，401 参数，输出至 `checkpoints/student_psf_model.pth`）；
4. `fit_empirical.py`：通过非线性最小二乘法将神经先验拟合为 13 参数解析公式，导出至 `checkpoints/hierarchical_empirical_params.json` 与 `shaders/hierarchical_empirical_psf.slang_inc`。

---

## 论文实验复现入口 (Reproduction Pipeline)

本项目提供统一复现调度器 [`reproduce_all_benchmarks.py`](reproduce_all_benchmarks.py)，覆盖刺激源生成、独立测试集评测、硬件计时、消融实验与着色器参数绑定审计：

```bash
# 运行独立测试集与基础复现阶段
python reproduce_all_benchmarks.py --generate-stimuli
python reproduce_all_benchmarks.py --evaluate-independent
python reproduce_all_benchmarks.py --verify-shader-binding
```

全部命令选项：

| 模块命令 | 阶段描述 | 对应论文位置 | 核心输出资产 |
| :--- | :--- | :--- | :--- |
| `python reproduce_all_benchmarks.py --generate-stimuli` | 生成 8 个独立无偏测试刺激源 (I1–I8) | 第 5 节 | `reproduction/data/stimuli/` |
| `python reproduce_all_benchmarks.py --evaluate-independent` | 独立测试集四变体评测 (Variants A–D) | Table 5 (`tab:ablation_res`), 补充材料 Table S3 | `reproduction/data/benchmarks/independent/independent_test_evaluation.json` |
| `python reproduce_all_benchmarks.py --filter-sensitivity` | 高斯预滤波尺度敏感性分析 (Raw, 3×3, 7×7) | Table 6 (`tab:filter_sens`) | `reproduction/data/benchmarks/metric_filter_sensitivity.json` |
| `python reproduce_all_benchmarks.py --benchmark-timing` | 4K UHD 稳态 GPU 延迟与批次间方差评测 (300 帧) | Table 2 (`tab:gpu_latency`) | `reproduction/data/benchmarks/final_pipeline_timing.json` |
| `python reproduce_all_benchmarks.py --benchmark-multi-res` | 四档标准视口 (960×720, 1280×960, 1600×1200, 2048×1536) 离屏 OpenGL Timer Query 基准 | Table 4 (`tab:multi_res_perf`) | 多分辨率计时 JSON |
| `python reproduce_all_benchmarks.py --evaluate-baselines` | RetroArch 原生基线 (Royale/Guest/Lottes) 独立测试集双域对比 | Table 3 (`tab:quality_res`) | 基线评测 JSON |
| `python reproduce_all_benchmarks.py --ablation-sc` | 严格正交受控切片饱和度与跨通道相互作用消融 | 第 4.2 节, 第 6 节 | `checkpoints/sc_ablation_results.json` |
| `python reproduce_all_benchmarks.py --distillation-benchmark` | 四级蒸馏保真度层级与 ColorChecker 24 色度学评测 | 第 6 节 | `checkpoints/four_tier_benchmark.json`, `colorchecker_benchmark_table.md` |
| `python reproduce_all_benchmarks.py --verify-consistency` | 论文数值断言自动化交叉校验（需先具备基准 JSON） | 全文各表与正文数值 | 校验报告 |
| `python reproduce_all_benchmarks.py --verify-shader-binding` | 着色器参数与权重加密哈希绑定核查（需 `crt_dataset_32x32.npz`） | 着色器实现与可重现性 | 18/18 校验通过报告 |
| `python reproduce_all_benchmarks.py --build-paper` | 调用 XeLaTeX 编译论文 PDF 并执行核验 | `main.pdf`, `main_en.pdf`, `supplementary.pdf` | 自动构建输出 |

> **执行模式说明**：
> - **默认模式 (`--frozen`)**：跳过本地 4K/多分辨率实时 GPU 计时，用于快速复现独立测试集与消融分析（`--evaluate-independent` 仍需本地可用的 OpenGL 上下文以通过 ModernGL 渲染四组着色器）。
> - **现场硬件实测 (`--live`)**：调用本机活跃 GPU 执行实时 ModernGL OpenGL Timer Query 计时，用于重新测量硬件延迟。

---

## 核心资产与目录结构

- **论文源文件与编译 PDF**：`paper_documents/paper_springer/`
  - `main_en.pdf` / `main.pdf`：主稿（12 页）
  - `supplementary.pdf`：补充材料（8 页）
- **标定与数据集说明**：`dataset/`（含 `calib_src_pts.npy`、`homography.npy`、`split_indices.npz` 及 [`dataset/README.md`](dataset/README.md)）
- **模型权重与解析参数**：`checkpoints/`
  - `checkpoints/best_psf_model.pth`（Teacher 神经网络，4,803 参数）
  - `checkpoints/student_psf_model.pth`（Distilled Student 网络，401 参数）
  - `checkpoints/hierarchical_empirical_params.json`（Variant C 分层经验公式，13 个标定解析参数）
  - `checkpoints/four_tier_benchmark.json`、`checkpoints/sc_ablation_results.json`
- **实时着色器 Presets**：`shaders/`
  - `shaders/crt-hierarchical-downsampled.slangp`（Variant C 主推方案）
  - `shaders/hierarchical_empirical_psf.slang_inc`（13 参数绑定着色器头文件）
- **程序化参考模型**：`generate_reference.py`、`crt_reference_spec.json`
- **复现框架与脚本**：`reproduce_all_benchmarks.py`、`reproduction/`

---

## 引用格式 (Citation)

如果你在研究或项目中使用了本代码或着色器，欢迎引用：

```bibtex
@article{zhao2026crtimitate,
  title   = {Two-Stage Real-Time CRT Simulation via a Neural-Prior-Guided Analytical PSF},
  author  = {Zhao, Sijie and Cheng, Xinyu and Niu, Kun},
  journal = {The Visual Computer (submitted manuscript)},
  year    = {2026},
  url     = {https://github.com/086541/CRT-Imitate}
}
```

## 开源协议 (License)

本项目代码与着色器基于 [MIT License](LICENSE) 开源。
