#!/usr/bin/env python3
"""Recompute the numbers in every report table from the result files in this repo.

    python3 report/make_tables.py             # prints the tables and writes report/tables.md

Table (LaTeX label)   Source file(s)
tab:alternatives      results/baseline_results.csv, results/b2_resolutions.csv (baseline/baseline.py)
tab:ladder            results/pruning-finetuning/latency_sweep/*.csv          (pruning/prune.py latency)
tab:struct            results/pruning-finetuning/pruning_metrics_68.csv       (pruning/prune.py prune)
tab:ft                results/pruning-finetuning/segformer_b2_pruned68_all_results.csv (pruning/finetune.py)
tab:precision         results_jetson_final/engine_precision/*.layers.csv, model_jetson/*.build.json
                      (training/quantization.py)
tab:results           results_jetson_final/measurement_summary.csv (training/evaluate.py) and, for the
                      B2 FP32 column, results/baseline_results.csv and pruning-finetuning/segformer_b2_test.csv
tab:ablation          derived from results_jetson_final/measurement_summary.csv
Engine file sizes (MiB) are not stored in the repo; they were read with `ls -l model/*.engine` on the board.
"""
from common import ROOT, PRUNE, CONFIGS, rows, summary, sweep, baselines, layer_counts

lines = []


def out(text=""):
    print(text)
    lines.append(text)


def table(title, header, body):
    out(f"\n### {title}\n")
    out("| " + " | ".join(header) + " |")
    out("|" + "---|" * len(header))
    for r in body:
        out("| " + " | ".join(str(v) for v in r) + " |")


def f2(x):
    return f"{x:.2f}"


# --- tab:alternatives -------------------------------------------------------------
b = baselines()
s = summary()
alt = [["S0: B2 FP16 TRT, 512", f2(s["S0"]["mean_iou_percent"][0]), f2(s["S0"]["latency_p50_ms"][0]),
        f2(s["S0"]["latency_p99_ms"][0]), f2(s["S0"]["latency_fps"][0]), f2(s["S0"]["energy_per_inference_mj"][0])]]
for name, label in [("SegFormer-B0", "B0, 512"), ("SegFormer-B1", "B1, 512"), ("SegFormer-B2", "B2, 512"),
                    ("SegFormer-B2-384", "B2, 384"), ("SegFormer-B2-320", "B2, 320"), ("SegFormer-B2-256", "B2, 256")]:
    r = b[name]
    alt.append([label, f2(float(r["mean_iou_percent"])), f2(float(r["latency_p50_ms"])),
                f2(float(r["latency_p99_ms"])), f2(float(r["latency_fps"])), f2(float(r["energy_per_inference_mj"]))])
table("tab:alternatives - simpler alternatives (PyTorch FP32, model alone, 1 session)",
      ["Model, input", "mIoU (%)", "P50 (ms)", "P99 (ms)", "FPS", "Energy (mJ)"], alt)

# --- tab:ladder -------------------------------------------------------------------
p99, p50 = sweep()
lad = []
for ratio in sorted(p99):
    v = sorted(p99[ratio])
    med = v[len(v) // 2]
    lad.append([ratio, f"{p50[ratio]:.1f}", f"{med:.1f}", f"{v[-1] - v[0]:.2f}" if len(v) > 1 else "--", len(v)])
table("tab:ladder - pruning sweep (FP32 TensorRT, model alone, jetson-lpcv-02)",
      ["Ratio (%)", "P50 (ms)", "P99 median (ms)", "Spread (ms)", "Sessions"], lad)

# --- tab:struct -------------------------------------------------------------------
m = rows(PRUNE / "pruning_metrics_68.csv")
st = []
for key, label in [("params_m", "Parameters (M)"), ("macs_g", "MACs (G)"), ("size_mib", "FP32 file (MiB)"),
                   ("channels_kept", "Channels in pruned layers")]:
    st.append([label, m[0][key], m[1][key]])
for blk, label in [("block 1", "MLP hidden, blocks 1-3"), ("block 4", "MLP hidden, blocks 4-7"),
                   ("block 8", "MLP hidden, blocks 8-13"), ("block 14", "MLP hidden, blocks 14-16"),
                   ("decoder fuse", "Decoder width")]:
    st.append([label, m[0][blk], m[1][blk]])
table("tab:struct - model before and after 68% pruning", ["", "B2", "Pruned 68%"], st)

# --- tab:ft -----------------------------------------------------------------------
ft = []
for r in rows(PRUNE / "segformer_b2_pruned68_all_results.csv"):
    ft.append([r["stage"], r["evaluated_on"].split(",")[0].split("(")[0].strip(), r["training_images"],
               f2(float(r["mean_iou_percent"])), f2(float(r["person_iou_percent"])), r["train_minutes"] or "--"])
table("tab:ft - finetuning recovery (report shows the 3,000-15,000 rows and the official val rows)",
      ["Model", "Evaluated on", "Images", "mIoU (%)", "Person IoU (%)", "Time (min)"], ft)

# --- tab:precision ----------------------------------------------------------------
pr = []
for c in CONFIGS:
    k = layer_counts(c)
    target = "INT8" if c in ("S1", "S3") else "FP16"
    mins, secs = divmod(k["build_s"], 60)
    pr.append([c, k["all"], k["reformat"], k["sigwait"], k["compute"], k["FP16"], k["INT8"], k["FP32"],
               f"{100 * k[target] / k['compute']:.1f}%", f"{int(mins)}:{secs:05.2f}"])
table("tab:precision - TensorRT layer precision",
      ["Config", "All rows", "Reformat", "Signal/wait", "Compute", "FP16", "INT8", "FP32", "Intended", "Build (min:s)"], pr)

# --- tab:results ------------------------------------------------------------------
metrics = [("mean_iou_percent", "mIoU (%)"), ("person_iou_percent", "Person IoU (%)"),
           ("latency_mean_ms", "Model alone mean (ms)"), ("latency_p50_ms", "Model alone P50 (ms)"),
           ("latency_p99_ms", "Model alone P99 (ms)"), ("latency_fps", "Model alone FPS"),
           ("energy_per_inference_mj", "Model alone energy (mJ)"),
           ("latency_e2e_mean_ms", "Full path mean (ms)"), ("latency_e2e_p50_ms", "Full path P50 (ms)"),
           ("latency_e2e_p99_ms", "Full path P99 (ms)"), ("latency_e2e_fps", "Full path FPS"),
           ("energy_e2e_per_inference_mj", "Full path energy (mJ)"),
           ("latency_preprocess_wall_mean_ms", "Preprocessing wall (ms)"),
           ("latency_inference_gpu_mean_ms", "Inference GPU (ms)"),
           ("latency_postprocess_wall_mean_ms", "Postprocessing wall (ms)"),
           ("latency_postprocess_gpu_mean_ms", "Postprocessing GPU (ms)")]
b2 = b["SegFormer-B2"]
b2_person = rows(PRUNE / "segformer_b2_test.csv")[0]
b2col = {"mean_iou_percent": b2["mean_iou_percent"], "person_iou_percent": b2_person.get("person_iou_percent", "--"),
         "latency_mean_ms": b2["latency_mean_ms"], "latency_p50_ms": b2["latency_p50_ms"],
         "latency_p99_ms": b2["latency_p99_ms"], "latency_fps": b2["latency_fps"],
         "energy_per_inference_mj": b2["energy_per_inference_mj"]}
res = []
for key, label in metrics:
    ref = b2col.get(key, "--")
    row = [label, f2(float(ref)) if ref not in ("--", "") else "--"]
    for c in CONFIGS:
        mean, spread = s[c].get(key, (None, None))
        row.append(f"{mean:.2f} ({spread:.2f})" if mean is not None else "--")
    res.append(row)
table("tab:results - mean (spread) over three sessions, jetson-lpcv-04; B2 FP32 PyTorch is one session",
      ["Metric", "B2 FP32 PyTorch", "S0", "S1", "S2", "S3"], res)

# --- tab:ablation -----------------------------------------------------------------
ab = []
for a, c, label in [("S0", "S1", "INT8 alone"), ("S0", "S2", "Prune + FT alone"),
                    ("S2", "S3", "INT8 after pruning"), ("S0", "S3", "Both")]:
    g = lambda cfg, k: s[cfg][k][0]
    ab.append([f"{label} ({a}->{c})",
               f"{g(a, 'latency_p99_ms') / g(c, 'latency_p99_ms'):.2f}x",
               f"{g(c, 'latency_e2e_fps') / g(a, 'latency_e2e_fps'):.2f}x",
               f"{g(a, 'energy_per_inference_mj') / g(c, 'energy_per_inference_mj'):.2f}x",
               f"{g(c, 'mean_iou_percent') - g(a, 'mean_iou_percent'):+.2f}",
               f"{g(c, 'person_iou_percent') - g(a, 'person_iou_percent'):+.2f}"])
table("tab:ablation - contribution of each stage (latency/energy old/new, FPS new/old)",
      ["Change", "Model P99", "Full path FPS", "Model energy", "dmIoU (pts)", "dPerson (pts)"], ab)

(ROOT / "report" / "tables.md").write_text("# Report tables, recomputed by report/make_tables.py\n" + "\n".join(lines) + "\n")
print("\nwrote report/tables.md")
