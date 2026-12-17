#!/usr/bin/env python3
"""Make the three report figures from the result files in this repo.

    python3 report/make_figures.py            # writes report/figures/*.pdf

fig_ladder.pdf    pruning sweep: model alone P99 vs ratio   <- results/pruning-finetuning/latency_sweep/*.csv
fig_tradeoff.pdf  accuracy vs throughput for S0-S3          <- results_jetson_final/measurement_summary.csv
fig_stages.pdf    full path time per frame by stage         <- results_jetson_final/measurement_summary.csv
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import ROOT, CONFIGS, summary, sweep

OUT = ROOT / "report" / "figures"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 8, "legend.fontsize": 7})
BLUE, ORNG, GRAY, GREEN = "#257de0", "#f47230", "#555555", "#e3f0e3"


def fig_ladder():
    p99, _ = sweep()
    three = {r: v for r, v in p99.items() if len(v) == 3}
    one = {r: v[0] for r, v in p99.items() if len(v) == 1}
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    xs = sorted(three)
    med = [sorted(three[x])[1] for x in xs]
    lo = [m - min(three[x]) for m, x in zip(med, xs)]
    hi = [max(three[x]) - m for m, x in zip(med, xs)]
    ax.plot(xs, med, color=BLUE, lw=1.2, zorder=2)
    ax.errorbar(xs, med, yerr=[lo, hi], fmt="o", ms=4, color=BLUE, capsize=2, zorder=3,
                label="3 sessions (median, range)")
    ax.scatter(list(one), list(one.values()), s=22, facecolor="white", edgecolor=ORNG, lw=1.4,
               zorder=4, label="1 session")
    ax.axhline(50, color=GRAY, ls="--", lw=0.9)
    ax.text(11, 50.8, "P99 = 50 ms", color=GRAY, fontsize=7)
    m68 = sorted(three[68])[1]
    ax.annotate(f"68%: {m68:.1f} ms", xy=(68, m68), xytext=(44, 44), fontsize=7,
                arrowprops=dict(arrowstyle="-", lw=0.6, color=GRAY))
    ax.set_xlabel("Pruning ratio (% of channels removed)")
    ax.set_ylabel("Model alone P99 latency (ms)")
    ax.set_xticks([10, 20, 30, 40, 50, 60, 70]); ax.set_ylim(40, 100)
    ax.grid(axis="y", color="#eeeeee", lw=0.6); ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_ladder.pdf")


def fig_tradeoff():
    s = summary()
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.45))
    panels = [(axs[0], "mean_iou_percent", 43.81, (30, 50), "(a) mIoU, ADE20K val (%)"),
              (axs[1], "person_iou_percent", 74.75, (66, 80), "(b) Person IoU, ADE20K val (%)")]
    for ax, metric, floor, ylim, label in panels:
        ax.fill_between([20, 42], floor, ylim[1], color=GREEN, lw=0, zorder=0)
        ax.text(20.6, ylim[1] - (ylim[1] - ylim[0]) * 0.08, "target region", fontsize=7, color="#2d6a2d")
        ax.axvline(20, color=GRAY, ls="--", lw=0.9); ax.axhline(floor, color=GRAY, ls="--", lw=0.9)
        ax.text(41.5, floor + (ylim[1] - ylim[0]) * 0.015, f"floor {floor}%", ha="right", fontsize=7, color=GRAY)
        ax.text(20.4, ylim[0] + (ylim[1] - ylim[0]) * 0.03, "20 FPS", fontsize=7, color=GRAY)
        for c in CONFIGS:
            fp, spread = s[c]["latency_e2e_fps"]
            alone, _ = s[c]["latency_fps"]
            y = s[c][metric][0]
            ax.plot([fp, alone], [y, y], color="#c8c8c8", lw=0.8, zorder=1)
            ax.errorbar(fp, y, xerr=spread / 2, fmt="o", ms=5, color=BLUE, capsize=2, zorder=3)
            ax.scatter(alone, y, s=26, marker="s", facecolor="white", edgecolor=ORNG, lw=1.4, zorder=3)
            dy = (ylim[1] - ylim[0]) * (0.035 if c in ("S0", "S2") else -0.075)
            ax.text(fp, y + dy, c, ha="center", fontsize=7)
        ax.set_xlim(0, 42); ax.set_ylim(*ylim)
        ax.set_xlabel("Throughput (frames per second), batch 1, 512x512")
        ax.set_ylabel(label); ax.grid(axis="y", color="#eeeeee", lw=0.6)
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, ms=5, label="Full path (binding)"),
               Line2D([], [], marker="s", ls="", mfc="white", mec=ORNG, mew=1.4, ms=5, label="Model alone (context)")]
    axs[0].legend(handles=handles, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3, w_pad=1.5); fig.savefig(OUT / "fig_tradeoff.pdf")


def fig_stages():
    s = summary()
    names = ["S0\nB2 FP16", "S1\nB2 INT8", "S2\nPruned FP16", "S3\nPruned INT8"]
    pre = [s[c]["latency_preprocess_wall_mean_ms"][0] for c in CONFIGS]
    inf = [s[c]["latency_inference_gpu_mean_ms"][0] for c in CONFIGS]
    post = [s[c]["latency_postprocess_gpu_mean_ms"][0] for c in CONFIGS]
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    x = range(4)
    ax.bar(x, pre, 0.55, color="#9fb7d6", edgecolor="white", lw=1, label="Preprocessing (CPU wall)")
    ax.bar(x, inf, 0.55, bottom=pre, color=BLUE, edgecolor="white", lw=1, label="Inference (GPU)")
    ax.bar(x, post, 0.55, bottom=[a + b for a, b in zip(pre, inf)], color=ORNG, edgecolor="white", lw=1,
           label="Mask conversion (GPU)")
    for i in x:
        t = pre[i] + inf[i] + post[i]
        ax.text(i, t + 1.2, f"{t:.1f}", ha="center", fontsize=7)
    ax.axhline(50, color=GRAY, ls="--", lw=0.9, label="50 ms per frame (20 FPS)")
    ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("Time per frame (ms)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="upper right", fontsize=6.5); ax.grid(axis="y", color="#eeeeee", lw=0.6)
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig_stages.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_ladder(); fig_tradeoff(); fig_stages()
    print(f"wrote {OUT}/fig_ladder.pdf, fig_tradeoff.pdf, fig_stages.pdf")
