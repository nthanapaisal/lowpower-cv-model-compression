Sources:
# Compression (Pruning and Quantization) on Segformer-B0
- Model Checkpoint: https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512
- Dataset HugginFace(ADE20K SceneParse150): https://huggingface.co/datasets/zhoubolei/scene_parse_150
- Dataset Source (ADE20K SceneParse150): http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip
- Original SegFormer Paper: https://arxiv.org/abs/2105.15203
---------------------------------------------------------------
Description:

---------------------------------------------------------------
Reference Model:
Segformer-B2 FP32

Models: 
S0: Quantized FP16 (Baseline)
S1: Quantized INT8 
S2: Pruned fine-tuning + FP16 
S3: Pruned fine-tuning + INT8 
S4: Pruned fine-tuning + FP16 + distillation 
---------------------------------------------------------------
Files: 

./baseline:
- All files for running baseline models in FP32 Pytorch for model selection from Segform Family in the proposal (Milestone 1)

./training 
- ./training/load_model.py to load models locally into ./model
- ./training/prune.py prune Segformer-B2 FP32
- ./training/finetune.py finetune on 1000 ADE20K training images, adding 1000 more each round (same epochs, no cap),
  scored on 2000 held-out training images (the validation set); stops at 43.81% mIoU or at a plateau (no ONNX);
  saves a checkpoint every epoch, so the same command resumes after a disconnect
- ./training/export.py pruned + finetune -> onnx
- ./training/evaluate.py evaluate models on the Jetson (S0-S4), Nikki (on main)
- ./training/quantization.py quantize S0 - S4
- ./training/distill.py

./model (git-ignored except the final pruned model): the pruned + fine-tuned ONNX and .pth for the Jetson
./results: subset_train_<N>.txt (training sets, 1000 and up), subset_heldout_2000.txt (validation set: held-out
  training images), pruning_metrics_68.* (six pruning metrics of the chosen 68% model)
./results/pruning: what the pruning stage hands over
  - pruned_latency.csv, pruned_latency_68_confirm.csv   Jetson P99 latency (3 sessions, spread)
  - segformer_b2_eval_only.csv            unpruned original on the validation set (reference)
  - segformer_b2_pruned68_ft_eval.csv     validation set: Top-1, correct/total, mIoU before and after each size
  - segformer_b2_pruned68_ft_sizes.csv    per training-set size: runtime, validation mIoU, gain, decision
  - segformer_b2_pruned68_ft_log.csv      runtime per epoch of the kept run, GPU
  - segformer_b2_pruned68_ft_summary.csv  mIoU and person IoU: base, pruned, pruned + fine-tuned
  - segformer_b2_pruned68_ft_test.csv     the one final score on the test set (official ADE20K validation)
  (every score file also has the person IoU, the class that matters for the security camera)
./output/pruning (git-ignored): working files (pruning_target.txt with the chosen ratio, 10-90% ladder metrics, pruned models before fine-tuning, refinement runs, full logs)

Locally Existings Directories:
- ./onnx
- ./model
- ./ade20k-scene-parse-150
---------------------------------------------------------------
Pre-req:
Data:
- Dataset Source (ADE20K SceneParse150): http://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip

Before running on Jetson run these scripts below and paste them /output_txt:
- ./scripts/board_status.sh
- lpcv
- ./scripts/python3 env_check.py

---------------------------------------------------------------
Flow:

Luke: load_model.py -> scripts/run_pipeline.sh --ratio 0.68
      (image lists -> original on validation set -> prune.py -> finetune.py (grow) -> export.py -> test set once)

Nikki: load_model.py -> (1) quantization.py -> (2) export.py  -> (3) evaluate.py -> (4) distill.py -> evaluate.py


