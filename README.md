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
- ./training/export.py pruned + finetune -> onnx
- ./training/evaluate.py evaluate models engines (S0-S4)
- ./training/quantization.py quantize S0 - S4
- ./training/distill.py

./pruning (pruning + fine-tuning, from dev/pruning)
- ./pruning/load_model.py loads B2 into ./model (copy used by the pruning scripts)
- ./pruning/prune.py prune Segformer-B2 FP32 (68% of MLP and decoder channels)
- ./pruning/finetune.py fine-tune the pruned model on a growing ADE20K training subset (3k -> 15k),
  scored on 2000 held-out training images; checkpoints every epoch, resumes after a disconnect
- ./pruning/export.py pruned + fine-tuned model -> onnx
- ./scripts/run_pipeline.sh runs the whole pruning pipeline

./model: the final pruned + fine-tuned ONNX and .pth (segformer_b2_pruned68_ft.*) are tracked; everything else is git-ignored
./results/pruning-finetuning: results of the pruning + fine-tuning stage (all_results.md/.csv, test-set scores,
  pruning metrics, image lists)

Locally Existings Directories:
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

Luke: pruning/load_model.py -> scripts/run_pipeline.sh --ratio 0.68
      (image lists -> original on validation set -> pruning/prune.py -> pruning/finetune.py (grow) -> pruning/export.py -> test set once)

Nikki: load_model.py -> (0) export.py into onnx -> (1) quantization.py engines -> (2) evaluate.py -> (4) distill.py -> evaluate.py


