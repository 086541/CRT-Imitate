import os
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DGPU_BENCH = ROOT / "reproduction/data/benchmarks/gl_timer_query_dgpu_standard_four_resolution_perpass_querypoolprimed_20261012.json"
IGPU_BENCH = ROOT / "reproduction/data/benchmarks/gl_timer_query_igpu_standard_four_resolution_perpass_querypoolprimed_20261012.json"
OUTPUT = ROOT / "paper_documents/paper_springer/fig5.png"

def main():
    d_dgpu = json.loads(DGPU_BENCH.read_text(encoding="utf-8"))
    d_igpu = json.loads(IGPU_BENCH.read_text(encoding="utf-8"))

    res_keys = ["960x720", "1280x960", "1600x1200", "2048x1536"]
    res_labels = ["960×720\n(3×)", "1280×960\n(4×)", "1600×1200\n(5×)", "2048×1536\n(6.4×)"]
    x_indices = np.arange(len(res_labels))

    method_map = {
        "Variant C (Ours)": "Variant_C",
        "CRT-Guest-Dr-Venom": "CRT_Guest_GL",
        "CRT-Royale": "CRT_Royale_GL",
        "CRT-Lottes": "CRT_Lottes_GL",
    }

    colors = {
        "Variant C (Ours)": "#15803d",     # Green
        "CRT-Guest-Dr-Venom": "#1d4ed8",   # Blue
        "CRT-Royale": "#6b21a8",           # Purple
        "CRT-Lottes": "#b45309",           # Amber/Brown
    }
    markers = {
        "Variant C (Ours)": "*",
        "CRT-Guest-Dr-Venom": "s",
        "CRT-Royale": "^",
        "CRT-Lottes": "D",
    }
    sizes = {
        "Variant C (Ours)": 320,
        "CRT-Guest-Dr-Venom": 160,
        "CRT-Royale": 160,
        "CRT-Lottes": 140,
    }

    # Extract timings from newest JSON
    timings_dgpu = {}
    timings_igpu = {}
    for label, mkey in method_map.items():
        timings_dgpu[label] = [d_dgpu["measurements"][r][mkey]["statistics"]["mean_ms"] for r in res_keys]
        timings_igpu[label] = [d_igpu["measurements"][r][mkey]["statistics"]["mean_ms"] for r in res_keys]

    # RAW PSNR values (frozen independent benchmark)
    psnr_dgpu = {
        "Variant C (Ours)": 23.816,
        "CRT-Guest-Dr-Venom": 24.498,
        "CRT-Royale": 18.172,
        "CRT-Lottes": 18.502,
    }
    psnr_igpu = {
        "Variant C (Ours)": 23.819,
        "CRT-Guest-Dr-Venom": 24.497,
        "CRT-Royale": 18.158,
        "CRT-Lottes": 18.503,
    }

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.2,
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 9.6), dpi=300)

    # -------------------------------------------------------------
    # -------------------------------------------------------------
    # Subplot (a): Quality–Latency: Discrete GPU
    # -------------------------------------------------------------
    ax1.set_title("(a) Quality–Latency: Discrete GPU",
                  fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")

    pts_dgpu = {name: (timings_dgpu[name][-1], psnr_dgpu[name]) for name in method_map}
    for name, (x, y) in pts_dgpu.items():
        ax1.scatter(x, y, color=colors[name], marker=markers[name], s=sizes[name],
                    edgecolor="black", linewidth=1.2, zorder=5, label=name)

    # Pareto frontier line between Variant C and CRT-Guest-Dr-Venom
    px1 = [pts_dgpu["Variant C (Ours)"][0], pts_dgpu["CRT-Guest-Dr-Venom"][0]]
    py1 = [pts_dgpu["Variant C (Ours)"][1], pts_dgpu["CRT-Guest-Dr-Venom"][1]]
    ax1.plot(px1, py1, color="#dc2626", linewidth=2.8, linestyle="-", zorder=4, label="Pareto Frontier")

    # Clean text callouts - positioned to avoid axis overlap
    ax1.text(pts_dgpu["Variant C (Ours)"][0], pts_dgpu["Variant C (Ours)"][1] - 0.70,
             f"({pts_dgpu['Variant C (Ours)'][0]:.3f} ms, {pts_dgpu['Variant C (Ours)'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["Variant C (Ours)"], ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax1.text(pts_dgpu["CRT-Guest-Dr-Venom"][0] + 0.018, pts_dgpu["CRT-Guest-Dr-Venom"][1] - 0.15,
             f"({pts_dgpu['CRT-Guest-Dr-Venom'][0]:.3f} ms, {pts_dgpu['CRT-Guest-Dr-Venom'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["CRT-Guest-Dr-Venom"], ha="left",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax1.text(pts_dgpu["CRT-Royale"][0] - 0.018, pts_dgpu["CRT-Royale"][1] - 0.55,
             f"({pts_dgpu['CRT-Royale'][0]:.3f} ms, {pts_dgpu['CRT-Royale'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["CRT-Royale"], ha="right",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax1.text(pts_dgpu["CRT-Lottes"][0], pts_dgpu["CRT-Lottes"][1] - 0.70,
             f"({pts_dgpu['CRT-Lottes'][0]:.3f} ms, {pts_dgpu['CRT-Lottes'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["CRT-Lottes"], ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax1.set_xlabel("Off-Screen GPU Latency at 2048×1536 (ms) — Lower is Better", fontsize=9.8, color="#334155", labelpad=8)
    ax1.set_ylabel("[ ↑ Higher Fidelity is Better ]\nRAW PSNR at 960×720 (dB, vs Procedural Reference)", fontsize=9.8, color="#334155", labelpad=10)
    ax1.set_xlim(0.04, 0.72)
    ax1.set_ylim(16.5, 26.0)
    ax1.grid(True, linestyle="--", color="#e2e8f0", alpha=0.8, zorder=1)

    # -------------------------------------------------------------
    # Subplot (b): Scaling: Discrete GPU
    # -------------------------------------------------------------
    ax2.set_title("(b) Scaling: Discrete GPU",
                  fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")

    y_offsets_b = {
        "Variant C (Ours)": 0.0,
        "CRT-Guest-Dr-Venom": +0.015,
        "CRT-Royale": -0.015,
        "CRT-Lottes": 0.0,
    }

    for name, y_vals in timings_dgpu.items():
        ax2.plot(x_indices, y_vals, color=colors[name], marker=markers[name], markersize=8.5,
                 linewidth=2.2, label=name, zorder=4)
        y_pos = y_vals[-1] + y_offsets_b[name]
        ax2.text(x_indices[-1] + 0.08, y_pos, f"{y_vals[-1]:.3f} ms",
                 fontsize=8.8, fontweight="bold", color=colors[name], va="center")

    ax2.set_xticks(x_indices)
    ax2.set_xticklabels(res_labels, fontsize=9.0, color="#334155")
    ax2.set_ylabel("Single-Frame Latency (ms)", fontsize=9.8, color="#334155", labelpad=8)
    ax2.set_xlabel("Display Viewport Resolution", fontsize=9.8, color="#334155", labelpad=8)
    ax2.set_xlim(-0.3, 3.8)
    ax2.set_ylim(0.0, 0.70)
    ax2.grid(True, linestyle="--", color="#e2e8f0", alpha=0.8, zorder=1)

    # -------------------------------------------------------------
    # Subplot (c): Quality–Latency: Integrated GPU
    # -------------------------------------------------------------
    ax3.set_title("(c) Quality–Latency: Integrated GPU",
                  fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")

    pts_igpu = {name: (timings_igpu[name][-1], psnr_igpu[name]) for name in method_map}
    for name, (x, y) in pts_igpu.items():
        ax3.scatter(x, y, color=colors[name], marker=markers[name], s=sizes[name],
                    edgecolor="black", linewidth=1.2, zorder=5)

    # Pareto frontier line for iGPU
    px3 = [pts_igpu["Variant C (Ours)"][0], pts_igpu["CRT-Guest-Dr-Venom"][0]]
    py3 = [pts_igpu["Variant C (Ours)"][1], pts_igpu["CRT-Guest-Dr-Venom"][1]]
    ax3.plot(px3, py3, color="#dc2626", linewidth=2.8, linestyle="-", zorder=4)

    ax3.text(pts_igpu["Variant C (Ours)"][0], pts_igpu["Variant C (Ours)"][1] - 0.70,
             f"({pts_igpu['Variant C (Ours)'][0]:.2f} ms, {pts_igpu['Variant C (Ours)'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["Variant C (Ours)"], ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax3.text(pts_igpu["CRT-Guest-Dr-Venom"][0] + 0.7, pts_igpu["CRT-Guest-Dr-Venom"][1] - 0.15,
             f"({pts_igpu['CRT-Guest-Dr-Venom'][0]:.2f} ms, {pts_igpu['CRT-Guest-Dr-Venom'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["CRT-Guest-Dr-Venom"], ha="left",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax3.text(pts_igpu["CRT-Royale"][0] - 0.7, pts_igpu["CRT-Royale"][1] - 0.55,
             f"({pts_igpu['CRT-Royale'][0]:.2f} ms, {pts_igpu['CRT-Royale'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["CRT-Royale"], ha="right",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax3.text(pts_igpu["CRT-Lottes"][0], pts_igpu["CRT-Lottes"][1] - 0.70,
             f"({pts_igpu['CRT-Lottes'][0]:.2f} ms, {pts_igpu['CRT-Lottes'][1]:.2f} dB)",
             fontsize=9.0, fontweight="bold", color=colors["CRT-Lottes"], ha="center",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", lw=1.0, alpha=0.95), zorder=6)

    ax3.set_xlabel("Off-Screen GPU Latency at 2048×1536 (ms) — Lower is Better", fontsize=9.8, color="#334155", labelpad=8)
    ax3.set_ylabel("[ ↑ Higher Fidelity is Better ]\nRAW PSNR at 960×720 (dB, vs Procedural Reference)", fontsize=9.8, color="#334155", labelpad=10)
    ax3.set_xlim(1.5, 31.0)
    ax3.set_ylim(16.5, 26.0)
    ax3.grid(True, linestyle="--", color="#e2e8f0", alpha=0.8, zorder=1)

    # -------------------------------------------------------------
    # Subplot (d): Scaling: Integrated GPU
    # -------------------------------------------------------------
    ax4.set_title("(d) Scaling: Integrated GPU",
                  fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")

    y_offsets_d = {
        "Variant C (Ours)": 0.0,
        "CRT-Guest-Dr-Venom": +0.8,
        "CRT-Royale": -0.8,
        "CRT-Lottes": 0.0,
    }

    for name, y_vals in timings_igpu.items():
        ax4.plot(x_indices, y_vals, color=colors[name], marker=markers[name], markersize=8.5,
                 linewidth=2.2, label=name, zorder=4)
        y_pos = y_vals[-1] + y_offsets_d[name]
        ax4.text(x_indices[-1] + 0.08, y_pos, f"{y_vals[-1]:.2f} ms",
                 fontsize=8.8, fontweight="bold", color=colors[name], va="center")

    ax4.set_xticks(x_indices)
    ax4.set_xticklabels(res_labels, fontsize=9.0, color="#334155")
    ax4.set_ylabel("Single-Frame Latency (ms)", fontsize=9.8, color="#334155", labelpad=8)
    ax4.set_xlabel("Display Viewport Resolution", fontsize=9.8, color="#334155", labelpad=8)
    ax4.set_xlim(-0.3, 3.8)
    ax4.set_ylim(0.0, 30.0)
    ax4.grid(True, linestyle="--", color="#e2e8f0", alpha=0.8, zorder=1)

    # Global Legend at top center with frameon=False
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=5, frameon=False, fontsize=10.2)

    plt.tight_layout(rect=[0, 0, 1, 0.96], w_pad=2.5, h_pad=2.0)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Successfully generated: {OUTPUT}")

if __name__ == "__main__":
    main()
