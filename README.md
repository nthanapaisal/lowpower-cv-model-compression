# Code and data behind the report

Thanapaisal and Le, "Model Compression for Semantic Segmentation in Edge Deployment" (CS 6301).
Repository: https://github.com/nthanapaisal/lowpower-cv-model-compression

## Scripts behind each table and figure

`report/make_tables.py` and `report/make_figures.py` rebuild every table and figure from the result files
listed below (`python3 report/make_tables.py`, `python3 report/make_figures.py`; no GPU or dataset needed).

| Report item | Result file(s) | Measured by |
|---|---|---|
| Pipeline figure | drawn in TikZ in the report source | none |
| Simpler alternatives table | `results/baseline_results.csv`, `results/b2_resolutions.csv` | `baseline/baseline.py` |
| Pruning sweep table and figure | `results/pruning-finetuning/latency_sweep/*.csv` | `pruning/prune.py latency` |
| Model before/after pruning table | `results/pruning-finetuning/pruning_metrics_68.csv` | `pruning/prune.py prune` |
| Finetuning recovery table | `results/pruning-finetuning/segformer_b2_pruned68_all_results.csv` | `pruning/finetune.py` (via `scripts/run_pipeline.sh`) |
| Layer precision table | `results_jetson_final/engine_precision/*.layers.csv`, `model_jetson/*.build.json` | `training/quantization.py` |
| Results table, accuracy vs throughput figure, time per frame figure | `results_jetson_final/measurement_summary.csv` | `training/evaluate.py` |
| Ablation table | `results_jetson_final/measurement_summary.csv` | derived by `report/make_tables.py` |
| Person counts in the text | ADE20K zip + `results/pruning-finetuning/subset_*.txt` | `scripts/count_person.py` |

## Datasets

- ADE20K SceneParse150 (zip): http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
  (used for pruning, finetuning, and person counts; place in the repo root)
- ADE20K SceneParse150 (Hugging Face): https://huggingface.co/datasets/zhoubolei/scene_parse_150
  (used for baseline, calibration, and engine evaluation; place in `./ade20k-scene-parse-150/`)

## Pretrained weights

- SegFormer-B2: https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512
- SegFormer-B1: https://huggingface.co/nvidia/segformer-b1-finetuned-ade-512-512
- SegFormer-B0: https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512
- Pruned and finetuned B2 (`segformer_b2_pruned68_ft.onnx`): not tracked in the repository; rebuild with
  `scripts/run_pipeline.sh --ratio 0.68 --start 3000 --step 3000 --max-images 15000`, or ask the authors.
