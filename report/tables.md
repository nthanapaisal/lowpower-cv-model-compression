# Report tables, recomputed by report/make_tables.py

### tab:alternatives - simpler alternatives (PyTorch FP32, model alone, 1 session)

| Model, input | mIoU (%) | P50 (ms) | P99 (ms) | FPS | Energy (mJ) |
|---|---|---|---|---|---|
| S0: B2 FP16 TRT, 512 | 45.81 | 48.22 | 48.73 | 20.72 | 526.98 |
| B0, 512 | 35.94 | 50.38 | 50.90 | 19.83 | 468.58 |
| B1, 512 | 40.95 | 71.03 | 71.38 | 14.08 | 692.61 |
| B2, 512 | 45.81 | 153.86 | 154.14 | 6.50 | 1573.71 |
| B2, 384 | 42.76 | 92.75 | 94.04 | 10.76 | 886.48 |
| B2, 320 | 40.69 | 64.04 | 64.74 | 15.59 | 613.67 |
| B2, 256 | 37.22 | 43.80 | 44.31 | 22.86 | 412.14 |

### tab:ladder - pruning sweep (FP32 TensorRT, model alone, jetson-lpcv-02)

| Ratio (%) | P50 (ms) | P99 median (ms) | Spread (ms) | Sessions |
|---|---|---|---|---|
| 10 | 94.3 | 95.3 | 0.14 | 3 |
| 20 | 81.3 | 81.9 | 0.11 | 3 |
| 30 | 76.0 | 76.6 | 0.06 | 3 |
| 40 | 68.3 | 68.9 | 0.10 | 3 |
| 50 | 56.0 | 56.7 | 0.12 | 3 |
| 60 | 54.6 | 55.3 | 0.17 | 3 |
| 62 | 53.2 | 53.7 | -- | 1 |
| 64 | 50.5 | 51.1 | -- | 1 |
| 66 | 51.9 | 52.7 | -- | 1 |
| 68 | 48.9 | 49.4 | 0.54 | 3 |
| 70 | 47.1 | 47.6 | 0.42 | 3 |

### tab:struct - model before and after 68% pruning

|  | B2 | Pruned 68% |
|---|---|---|
| Parameters (M) | 27.462 | 16.561 |
| MACs (G) | 62.338 | 18.049 |
| FP32 file (MiB) | 104.91 | 63.32 |
| Channels in pruned layers | 20480 | 6557 |
| MLP hidden, blocks 1-3 | 256 | 82 |
| MLP hidden, blocks 4-7 | 512 | 164 |
| MLP hidden, blocks 8-13 | 1280 | 410 |
| MLP hidden, blocks 14-16 | 2048 | 655 |
| Decoder width | 768 | 246 |

### tab:ft - finetuning recovery (report shows the 3,000-15,000 rows and the official val rows)

| Model | Evaluated on | Images | mIoU (%) | Person IoU (%) | Time (min) |
|---|---|---|---|---|---|
| original (unpruned) | validation set | 0 | 75.31 | 83.24 | -- |
| pruned 68%, before fine-tuning | validation set | 0 | 0.28 | 0.69 | -- |
| pruned 68% + fine-tuned | validation set | 1000 | 20.14 | 57.42 | 20.7 |
| pruned 68% + fine-tuned | validation set | 2000 | 28.38 | 63.73 | 41.2 |
| pruned 68% + fine-tuned | validation set | 3000 | 32.58 | 65.81 | 63.1 |
| pruned 68% + fine-tuned | validation set | 4000 | 35.24 | 67.11 | 82.0 |
| pruned 68% + fine-tuned | validation set | 6000 | 37.81 | 68.56 | 126.2 |
| pruned 68% + fine-tuned | validation set | 9000 | 41.15 | 69.88 | 189.8 |
| pruned 68% + fine-tuned | validation set | 12000 | 42.77 | 71.11 | 252.7 |
| pruned 68% + fine-tuned (kept, final) | validation set | 15000 | 44.26 | 72.33 | 314.9 |
| pruned 68% + fine-tuned (kept, final) | TEST: official ADE20K val | 15000 | 35.66 | 70.72 | -- |

### tab:precision - TensorRT layer precision

| Config | All rows | Reformat | Signal/wait | Compute | FP16 | INT8 | FP32 | Intended | Build (min:s) |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 288 | 42 | 10 | 236 | 223 | 0 | 13 | 94.5% | 11:52.60 |
| S1 | 290 | 43 | 10 | 237 | 208 | 18 | 11 | 7.6% | 13:43.10 |
| S2 | 295 | 43 | 12 | 240 | 226 | 0 | 14 | 94.2% | 4:21.45 |
| S3 | 295 | 43 | 12 | 240 | 209 | 17 | 14 | 7.1% | 32:45.05 |

### tab:results - mean (spread) over three sessions, jetson-lpcv-04; B2 FP32 PyTorch is one session

| Metric | B2 FP32 PyTorch | S0 | S1 | S2 | S3 |
|---|---|---|---|---|---|
| mIoU (%) | 45.81 | 45.81 (0.00) | 45.50 (0.00) | 35.65 (0.00) | 35.33 (0.00) |
| Person IoU (%) | 76.75 | 76.74 (0.00) | 76.75 (0.00) | 70.71 (0.00) | 70.20 (0.00) |
| Model alone mean (ms) | 153.87 | 48.25 (0.41) | 43.83 (0.11) | 28.24 (0.10) | 26.35 (0.04) |
| Model alone P50 (ms) | 153.86 | 48.22 (0.46) | 43.77 (0.15) | 28.25 (0.06) | 26.32 (0.04) |
| Model alone P99 (ms) | 154.14 | 48.73 (0.49) | 44.47 (0.21) | 28.54 (0.03) | 26.60 (0.01) |
| Model alone FPS | 6.50 | 20.72 (0.17) | 22.82 (0.06) | 35.41 (0.13) | 37.95 (0.06) |
| Model alone energy (mJ) | 1573.71 | 526.98 (3.86) | 454.73 (1.17) | 272.55 (0.44) | 244.92 (1.02) |
| Full path mean (ms) | -- | 78.69 (0.23) | 74.30 (0.19) | 57.03 (0.28) | 54.46 (1.10) |
| Full path P50 (ms) | -- | 78.83 (0.18) | 74.39 (0.04) | 57.07 (0.28) | 54.55 (1.47) |
| Full path P99 (ms) | -- | 79.68 (0.84) | 74.92 (0.36) | 58.59 (1.15) | 55.59 (0.25) |
| Full path FPS | -- | 12.71 (0.04) | 13.46 (0.03) | 17.54 (0.08) | 18.36 (0.37) |
| Full path energy (mJ) | -- | 706.61 (4.61) | 634.73 (1.70) | 449.77 (6.96) | 416.05 (3.77) |
| Preprocessing wall (ms) | -- | 18.26 (0.31) | 18.31 (0.35) | 16.68 (0.37) | 16.22 (0.75) |
| Inference GPU (ms) | -- | 49.62 (0.05) | 45.26 (0.04) | 29.58 (0.27) | 27.52 (0.36) |
| Postprocessing wall (ms) | -- | 48.70 (0.54) | 43.77 (0.29) | 30.23 (0.25) | 27.80 (0.42) |
| Postprocessing GPU (ms) | -- | 10.25 (0.06) | 10.19 (0.12) | 10.25 (0.10) | 10.22 (0.03) |

### tab:ablation - contribution of each stage (latency/energy old/new, FPS new/old)

| Change | Model P99 | Full path FPS | Model energy | dmIoU (pts) | dPerson (pts) |
|---|---|---|---|---|---|
| INT8 alone (S0->S1) | 1.10x | 1.06x | 1.16x | -0.31 | +0.01 |
| Prune + FT alone (S0->S2) | 1.71x | 1.38x | 1.93x | -10.16 | -6.03 |
| INT8 after pruning (S2->S3) | 1.07x | 1.05x | 1.11x | -0.32 | -0.51 |
| Both (S0->S3) | 1.83x | 1.45x | 2.15x | -10.48 | -6.55 |
