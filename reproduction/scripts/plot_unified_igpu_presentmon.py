"""Regenerate the paper's unified RetroArch/Vulkan performance figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "reproduction" / "data" / "benchmarks" / "unified_igpu_retroarch_presentmon_20261012" / "unified_igpu_retroarch_presentmon_20261012.json"
OUTPUT = ROOT / "paper_documents" / "paper_springer" / "fig5.png"


def main() -> None:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    methods = ["Variant_C", "CRT_Royale", "CRT_Guest", "CRT_Lottes"]
    labels = ["Variant C", "CRT-Royale", "CRT-Guest", "CRT-Lottes"]
    colors = ["#16834a", "#7650a8", "#2871c8", "#c56718"]
    x = np.arange(len(methods))
    gpu = [data["measurements"][name]["gpu_active_statistics"] for name in methods]
    present = [data["measurements"][name]["present_interval_statistics"] for name in methods]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.edgecolor": "#657184",
        "axes.labelcolor": "#27364b",
        "xtick.color": "#27364b",
        "ytick.color": "#27364b",
        "text.color": "#172337",
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.25), constrained_layout=True)
    for ax, stats, title, ylabel, show_p95 in [
        (axes[0], gpu, "GPU-active duration (primary metric)", "Per-frame duration (ms)", True),
        (axes[1], present, "Present interval (context only)", "Interval between presents (ms)", False),
    ]:
        means = [s["mean_ms"] for s in stats]
        stds = [s["std_ms"] for s in stats]
        bars = ax.bar(x, means, color=colors, width=0.64, edgecolor="white", linewidth=0.8, zorder=3)
        ax.errorbar(x, means, yerr=stds, fmt="none", ecolor="#25364d", elinewidth=1.3, capsize=4, capthick=1.2, zorder=4)
        ymax = max(means) + max(stds) * 2.4
        for i, (bar, stat) in enumerate(zip(bars, stats)):
            label = f"{stat['mean_ms']:.3f}"
            if show_p95:
                label += f"\nP95 {stat['p95_ms']:.3f}"
            ax.text(bar.get_x() + bar.get_width() / 2, means[i] + stds[i] + ymax * 0.025, label,
                    ha="center", va="bottom", fontsize=9, color="#223148")
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, labels, rotation=10, ha="right")
        ax.set_ylim(0, ymax * 1.20)
        ax.grid(axis="y", color="#dce3ec", linewidth=0.8, linestyle="--", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#aeb9c7")

    fig.suptitle("Unified RetroArch/Vulkan benchmark · AMD integrated GPU · 2564 × 1540",
                 x=0.04, ha="left", fontsize=15, fontweight="bold", color="#14243a")
    fig.text(0.04, -0.02,
             "Bars show the mean; error bars show per-frame SD. Two runs × 1,200 measured frames per shader after 300 warm-up frames (n = 2,400). Present intervals are not displayed FPS.",
             fontsize=9.2, color="#46566d")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
