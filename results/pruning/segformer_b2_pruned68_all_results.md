# Pruning stage: all results (SegFormer-B2, 68% channel pruning, fine-tuned, FP32)

Accuracy is on the validation set (2,000 held-out ADE20K training images, never trained on) unless marked TEST.
The validation set comes from images the original checkpoint was trained on, so its scores run high;
only the TEST row (official ADE20K val, scored once) counts against the 43.81% mIoU floor.

## Accuracy

```
model                          imgs     miou   person     top1    gain  train time  run
original                          -   75.31%   83.24%   92.78%                      both
pruned                            -    0.28%    0.69%   11.17%                      both
pruned+ft                     1,000   20.14%   57.42%   71.32%             ~21 min  earlier (1k steps)
pruned+ft                     2,000   28.38%   63.73%   74.85%   +8.24     ~41 min  earlier (1k steps)
pruned+ft                     3,000   31.97%   66.13%   76.44%   +3.59     ~62 min  earlier (1k steps)
pruned+ft                     4,000   35.24%   67.11%   77.56%   +3.27     ~82 min  earlier (1k steps)
pruned+ft                     3,000   32.58%   65.81%   76.63%              63 min  final (3k steps)
pruned+ft                     6,000   37.81%   68.56%   79.04%   +5.23       2.1 h  final (3k steps)
pruned+ft                     9,000   41.15%   69.88%   80.18%   +3.34       3.2 h  final (3k steps)
pruned+ft                    12,000   42.77%   71.11%   81.05%   +1.62       4.2 h  final (3k steps)
pruned+ft (kept)             15,000   44.26%   72.33%   81.54%   +1.49       5.2 h  final (3k steps)
TEST pruned+ft (kept)        15,000   35.66%   70.72%   77.42%                      final (3k steps)
```

Original B2 on official ADE20K val (Milestone 1 baseline): 45.81% mIoU; floor 43.81%.
Earlier-run rows (1k steps) come from that run's console log; its files were lost in a Colab disconnect.
Every round restarts from the pruned model: 10 epochs, AdamW 6e-5, batch 1 x 8 accumulation, seed 0, Tesla T4.

## Structure (identical for every fine-tuned model)

| | original | pruned 68% (and fine-tuned) |
|---|---|---|
| params | 27,461,974 | 16,561,075 |
| MACs (512x512) | 62.34 G | 18.05 G |
| file size | 104.9 MiB | 63.3 MiB |
| channels kept | 20,480 | 6,557 of 20,480 |
| sparsity | - | 39.7% of params, 68.0% of channels, 71.0% of MACs removed |

Layers changed per block: see results/pruning_metrics_68.txt.

## Latency (Jetson Orin Nano, 15 W, TensorRT FP32, 3 sessions x 1,000 runs, 60 s cooldown)

A difference counts only if it is larger than the spread between sessions.

```
ratio    P50 ms  P99 ms  spread    FPS  P99 per session        meets 50 ms
10%       94.26   95.32    0.14   10.6  95.198 95.320 95.335   no
20%       81.35   81.86    0.11   12.3  81.862 81.760 81.872   no
30%       76.03   76.59    0.06   13.2  76.531 76.594 76.596   no
40%       68.28   68.85    0.10   14.7  68.860 68.764 68.853   no
50%       55.96   56.65    0.12   17.9  56.562 56.686 56.654   no
60%       54.64   55.31    0.17   18.3  55.423 55.307 55.252   no
70%       47.09   47.64    0.42   21.2  47.640 47.976 47.556   yes
62%       53.15   53.69       -   18.8  53.694 (1 session)     no
64%       50.48   51.14       -   19.8  51.143 (1 session)     no
66%       51.91   52.68       -   19.2  52.684 (1 session)     no
68%       48.87   49.40    0.54   20.4  49.143 49.398 49.684   yes
```

Refinement between 60% and 70%: 62-66% missed 50 ms (one session each); 68% met it, confirmed in three sessions,
so 68% is the smallest ratio that meets the target.

## Runtime (Colab, Tesla T4)

| step | minutes | note |
|---|---|---|
| 1 image lists (training sets, validation set) | 0.2 | copies images out of the ADE20K zip |
| 2 unpruned original on the validation set | 2.52 | 2,000 held-out images |
| 3 prune to 68% | 0.7 | no data used |
| 4a fine-tuning, training only (all rounds) | 946.7 | 3k 63.1 + 6k 126.2 + 9k 189.8 + 12k 252.7 + 15k 314.9 min |
| 4b fine-tuning, validation scoring (before + each round) | 8.8 | 6 passes of 2,000 images |
| 5 export the kept model to ONNX | 0.2 | includes the onnxruntime check |
| 6 final score on the test set (official ADE20K val) | 1.42 | run once |
| total | 960.5 | fine-tuning ran across 2 Colab sessions (resumed from saved progress); restart overhead not included |
