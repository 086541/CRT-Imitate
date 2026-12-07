# 论文复现实验

当前复现实验围绕独立测试集 I1–I8 和单独的 S3 benchmark 组织。I1–I8 输入位于 `data/stimuli/` 根目录，S3 输入为 `data/stimuli/S3_Sonic_GreenHill_320x240.png`。

## 保留的实验资产

- `data/benchmarks/independent/renders/`：Variant A–D 在 I1–I8 上的冻结渲染。
- `data/benchmarks/four_native_20260915_214106/`：Variant C 与公开基线在 I1–I8 上的原生渲染和日志。
- `data/benchmarks/multi_resolution_hardware_timings.json`：独显稳态多分辨率测时。
- `data/benchmarks/igpu_multi_resolution_hardware_timings.json`：核显稳态多分辨率测时。
- `data/benchmarks/unified_igpu_retroarch_presentmon_20261012/`：Variant C、CRT-Royale、CRT-Guest-Advanced 与 CRT-Lottes 在 AMD Radeon 核显上的同口径 RetroArch/Vulkan 逐帧 GPU 活跃时间基准；包含汇总结果、逐帧样本、PresentMon 原始 CSV、RetroArch 日志及当时使用的配置。
- `data/benchmarks/metric_filter_sensitivity.json`：I1–I8 预滤波敏感性结果。
- `data/benchmarks/igpu_independent_quality_evaluation.json`：I1–I8 核显质量评测。

独立测试评测器是 `scripts/evaluate_independent_testset.py`，按 manifest 只读取 I1–I8；同目录的 S3 Sonic 图像是独立 benchmark，不会进入该评测。生成器是 `scripts/generate_independent_stimuli.py`，使用 `data/stimuli/` 保存 I1–I8 和 manifest。论文 Springer 源文件位于 `../paper_documents/paper_springer/main.tex`。

统一固定分辨率基准的运行器为 `scripts/benchmark_presentmon_fixed_resolution.py`，图表可由 `scripts/plot_unified_igpu_presentmon.py` 从归档 JSON 重新生成。PresentMon ETW 采集需要管理员终端。主指标 `msGPUActive` 是 RetroArch 进程对应的逐帧 GPU 活跃时间；`msBetweenPresents` 另作上下文记录，二者均不代表游戏的实际显示 FPS。
