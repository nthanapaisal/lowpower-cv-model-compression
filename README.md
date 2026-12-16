# Model Compression for Semantic Segmentation in Edge Deployment

CS 6301 (Low-Power Computer Vision) final project by Supakjeera Thanapaisal and Luke Le.

We compress SegFormer-B2 (ADE20K, 512x512) for an airport security camera on an NVIDIA Jetson Orin
Nano 8 GB at 15 W, and compare INT8 quantization, structured pruning with finetuning, and both together.
Target: at least 20 FPS on the full path (preprocessing + inference + mask conversion), at least
43.81% mIoU and at least 74.75% Person IoU on the 2,000 official ADE20K validation images.

| Config | What it is | mIoU | Person IoU | Full path FPS |
|---|---|---|---|---|
| S0 | B2, FP16 TensorRT (baseline) | 45.81% | 76.74% | 12.71 |
| S1 | B2, INT8 TensorRT (implicit PTQ) | 45.50% | 76.75% | 13.46 |
| S2 | B2 pruned 68% + finetuned, FP16 TensorRT | 35.65% | 70.71% | 17.54 |
| S3 | B2 pruned 68% + finetuned, INT8 TensorRT (final) | 35.33% | 70.20% | 18.36 |
| S4 | S2 + knowledge distillation | not built | | |

No configuration meets the target. All S0-S3 numbers are means of three sessions on `jetson-lpcv-04`
(`results_jetson_final/measurement_summary.csv`).

---

## Datasets and pretrained weights

| What | Where to get it | Used by |
|---|---|---|
| ADE20K SceneParse150 (zip, train + val with labels) | http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip | `pruning/` (training subsets, check set, official val), `scripts/count_person.py`. Put the zip in the repo root. |
| ADE20K SceneParse150 (Hugging Face copy, validation split) | https://huggingface.co/datasets/zhoubolei/scene_parse_150 | `baseline/baseline.py`, `training/evaluate.py`, `training/calibration_data.py`. Download into `./ade20k-scene-parse-150/`. |
| SegFormer-B2 checkpoint (base model) | https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512 | everything; `training/load_model.py` / `pruning/load_model.py` save it to `./model/` |
| SegFormer-B0 / B1 checkpoints (alternatives) | https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512, https://huggingface.co/nvidia/segformer-b1-finetuned-ade-512-512 | `baseline/baseline.py` |
| Pruned + finetuned B2 (`segformer_b2_pruned68_ft.onnx` / `.pth`) | Not tracked (63 MB, `model/` is git-ignored). Rebuild with the pruning pipeline below, or ask the authors. | `training/quantization.py` (S2, S3) |
| INT8 calibration set (1,000 ADE20K training images, seed 0) | Built by `training/calibration_data.py` into `./ade20k-calibration-1000/` | `training/quantization.py` |

Paper: E. Xie et al., "SegFormer," NeurIPS 2021, https://arxiv.org/abs/2105.15203

## Which script produces each table and figure in the report

`report/make_tables.py` recomputes every table from the files in this repo and writes `report/tables.md`.
`report/make_figures.py` redraws every figure into `report/figures/`. Both only read result files, so they
run anywhere (no GPU, no board, no dataset).

| Report item | Data file(s) | Script that measured the data | Script that makes the table/figure |
|---|---|---|---|
| Fig. 1, pipeline diagram | (none; drawn in TikZ in the report source) | | |
| Table: simpler alternatives (B0, B1, B2 at 512/384/320/256) | `results/baseline_results.csv`, `results/b2_resolutions.csv` | `baseline/baseline.py` (PyTorch FP32, `jetson-lpcv-04`) | `report/make_tables.py` |
| Table: pruning sweep; Fig.: P99 vs pruning ratio | `results/pruning-finetuning/latency_sweep/*.csv` | `pruning/prune.py latency` (FP32 TensorRT, `jetson-lpcv-02`) | `report/make_tables.py`, `report/make_figures.py` (`fig_ladder.pdf`) |
| Table: model before/after 68% pruning | `results/pruning-finetuning/pruning_metrics_68.csv` / `.txt` | `pruning/prune.py prune` | `report/make_tables.py` |
| Table: finetuning recovery | `results/pruning-finetuning/segformer_b2_pruned68_all_results.csv` / `.md` | `pruning/finetune.py` via `scripts/run_pipeline.sh` (Colab T4) | `report/make_tables.py` |
| Table: TensorRT layer precision | `results_jetson_final/engine_precision/*.layers.csv`, `model_jetson/*.build.json` | `training/quantization.py` | `report/make_tables.py` (engine file sizes were read with `ls -l` on the board) |
| Table: results S0-S3; Fig.: accuracy vs throughput; Fig.: time per frame by stage | `results_jetson_final/measurement_summary.csv` (per session: `jetson_measurements.csv`, `measurement_sessions.csv`) | `training/evaluate.py` (3 sessions, `jetson-lpcv-04`) | `report/make_tables.py`, `report/make_figures.py` (`fig_tradeoff.pdf`, `fig_stages.pdf`) |
| B2 FP32 PyTorch column of the results table | `results/baseline_results.csv` (mIoU, latency, energy); `results/pruning-finetuning/segformer_b2_test.csv` (Person IoU) | `baseline/baseline.py`; `pruning/finetune.py` | `report/make_tables.py` |
| Table: contribution of each stage (ablation) | `results_jetson_final/measurement_summary.csv` | (derived) | `report/make_tables.py` |
| Person counts in the text (532 of 2,000 val images, 3,767 of 15,000 training images) | ADE20K zip + `results/pruning-finetuning/subset_*.txt` | `scripts/count_person.py` | same |

```bash
python3 report/make_tables.py     # needs only Python 3
python3 report/make_figures.py    # needs matplotlib
```

## Repository layout

```
baseline/baseline.py         Milestone 1: B0/B1/B2 and B2 at smaller inputs, PyTorch FP32, accuracy/latency/energy
pruning/                     Luke: pruning + finetuning (Colab T4) and the ratio sweep (Jetson)
  load_model.py              download B2 into ./model (TorchScript)
  prune.py                   subcommands: subset (image lists), prune, latency (sweep), onnx
  finetune.py                finetune on nested class-stratified subsets, score on the check set / official val
  export.py                  .pth / .torchscript.pt -> fixed-shape ONNX (opset 17), with an onnxruntime check
training/                    Nikki: export, TensorRT engines and Jetson evaluation
  load_model.py, export.py   B2 -> TorchScript -> ONNX
  inspect_onnx.py            ONNX graph check (opset, shapes)
  calibration_data.py        1,000-image INT8 calibration set
  quantization.py            build S0-S3 engines (modified_lab1_trt.py) + layer precision reports
  evaluate.py                accuracy, model alone and full path latency, energy, stage timings (one session per run)
  distill.py, finetune.py    empty placeholders (S4 was not built)
helpers/                     course-supplied lab1_trt.py and power_window.py
scripts/
  run_pipeline.sh            pruning pipeline for one ratio, start to finish
  env_check.py, board_status.sh   course board checks, run before every Jetson session
  count_person.py            person-class image counts per set
report/                      make_tables.py, make_figures.py, figures/, tables.md
results/                     Milestone 1 baselines; results/pruning-finetuning/ for the pruning stage
results_jetson_final/        final S0-S3 measurements used in the report
results_jetson/              an earlier measurement run (kept for reference; not used in the report)
model_jetson/                engine build info and layer reports
output_txt/                  console logs of the board sessions (environment checks included)
```

## Reproducing

Board sessions: run `scripts/board_status.sh measurement`, enter the `lpcv` container, run
`python3 scripts/env_check.py --role measurement`, and save the output in `output_txt/`.

```bash
# 1. Milestone 1 baselines (jetson-lpcv-04)
python3 baseline/baseline.py --output results/baseline_results.csv
python3 baseline/baseline.py --b2-resolutions 512 384 320 256 --output results/b2_resolutions.csv

# 2. Pruning ratio sweep (Jetson; FP32 TensorRT, model alone P99, 3 sessions per ratio)
python3 pruning/load_model.py
python3 pruning/prune.py prune                          # 10%, 20%, ... candidates + metrics
python3 pruning/prune.py latency                        # stops at the first ratio with P99 <= 50 ms (70%)
python3 pruning/prune.py prune --ratios 0.62 0.64 0.66 0.68   # refine between 60% and 70%
python3 pruning/prune.py latency --sessions 1 model/segformer_b2_pruned6{2,4,6,8}.onnx \
  --output results/pruned_latency_refine.csv
# the CSVs used in the report are in results/pruning-finetuning/latency_sweep/

# 3. Prune 68%, finetune 3k -> 15k images, export, score once on official val (Colab T4, ~16 h)
scripts/run_pipeline.sh --ratio 0.68 --start 3000 --step 3000 --max-images 15000

# 4. Engines and evaluation (jetson-lpcv-04)
python3 training/load_model.py
python3 training/export.py model/segformer_b2.torchscript.pt --output-dir model
python3 training/calibration_data.py
python3 training/quantization.py --model baseline --data-root ./ade20k-calibration-1000   # S0, S1
python3 training/quantization.py --model pruned   --data-root ./ade20k-calibration-1000   # S2, S3
for s in 1 2 3; do
  python3 training/evaluate.py --engine model/s0_fp16.engine --engine model/s1_int8.engine \
    --engine model/s2_fp16.engine --engine model/s3_int8.engine --session $s --board-hostname jetson-lpcv-04
done

# 5. Report tables and figures
python3 report/make_tables.py
python3 report/make_figures.py
```

Software: Jetson Linux R36.4.7, Python 3.12.3, PyTorch 2.8.0a0, TensorRT 10.11.0.33, CUDA 12.9 (board);
Python 3.13, PyTorch 2.14.1, transformers 5.22.1, torch-pruning 1.6.1, ONNX 1.23.2, onnxruntime 1.32.0
(Colab T4). See `requirements.txt`.

## Known limitations

- The pruning sweep ran on `jetson-lpcv-02` (a training board), and the environment check was not run
  before those sessions, so its 15 W clocks are unconfirmed. The sweep was only used to pick the ratio.
- Every finetuning run used one seed (0).
- The PyTorch alternatives were measured in single sessions, not as TensorRT engines.
