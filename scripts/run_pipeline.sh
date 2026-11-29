#!/usr/bin/env bash
# One pruning ratio, start to finish. Run on Colab or a GPU machine; this only
# prepares the model for deployment and measurement on the Jetson.
#
#   image lists -> original on validation set -> prune -> fine-tune (grow 1000, 2000, 3000, ...)
#   -> export to ONNX -> one final score on the test set
#
#   scripts/run_pipeline.sh --ratio 0.68
#   scripts/run_pipeline.sh --ratio auto                    # the ratio `prune.py latency` chose (output/pruning/pruning_target.txt)
#   scripts/run_pipeline.sh --ratio 0.68 --max-steps 20     # quick smoke/timing run (writes to output/pruning/smoke)
#   scripts/run_pipeline.sh --ratio 0.68 --size 10000       # one fixed training set of 10,000 images, no growing
#   scripts/run_pipeline.sh --ratio 0.68 --start 3000 --step 3000 --max-images 18000   # 3k, 6k, ... at most 18k
#   scripts/run_pipeline.sh --ratio 0.68 --no-test          # stop before the test set
#   scripts/run_pipeline.sh --ratio 0.68 --fresh            # discard an unfinished run instead of continuing it
#   scripts/run_pipeline.sh --ratio 0.68 --batch 8          # 8 images per GPU step instead of 1 (faster on Colab);
#                                                           # 8 images per weight update either way, so a run can
#                                                           # continue with a different --batch
#
# Resuming: fine-tuning saves its progress in output/pruning/resume/ (a checkpoint after every epoch, and
# every finished round). If the session ends, run the SAME command again: it continues from the last
# finished epoch. (Image lists, the original's score and pruning are quick and simply run again.)
#   scripts/run_pipeline.sh --ratio 0.68 --dry-run          # print the commands only
#
# Three image sets, kept apart (see training/finetune.py):
#   training set    results/subset_train_1000.txt, then _2000.txt, _3000.txt, ... (ADE20K train, nested)
#   validation set  results/subset_heldout_2000.txt (2,000 other ADE20K train images, never trained on)
#   test set        the official 2,000 ADE20K validation images, scored once at the end
# Fine-tuning starts at 1000 training images and adds --step (1000) each time with the same epochs,
# with no fixed cap. It stops when the validation mIoU reaches 43.81%, when the next size adds less
# than 1 point (plateau), or when no unused training images are left. The best is kept.
#
# Needs model/segformer_b2.torchscript.pt (load_model.py) and ADEChallengeData2016.zip in the repo
# folder (the image lists are made once and kept; their images are copied out of the zip every run).
#
# Where files go:
#   model/segformer_b2_prunedNN_ft.onnx, .pth          the model for the Jetson
#   results/pruning_metrics_NN.txt, .csv              the six pruning metrics
#   results/subset_*.txt                              the image lists
#   results/pruning/segformer_b2_eval_only.csv        unpruned original on the validation set (reference)
#   results/pruning/segformer_b2_prunedNN_ft_eval.csv     validation scores: before, after each size
#   results/pruning/segformer_b2_prunedNN_ft_sizes.csv    per size: runtime, validation mIoU, decision
#   results/pruning/segformer_b2_prunedNN_ft_log.csv      runtime per epoch of the kept run, GPU
#   results/pruning/segformer_b2_prunedNN_ft_summary.csv  mIoU + person IoU: base, pruned, fine-tuned
#   results/pruning/segformer_b2_prunedNN_ft_test.csv     the one test-set score
#   results/pruning/segformer_b2_prunedNN_runtime.csv     minutes per pipeline step (prune, each eval, fine-tune, ...)
#   output/pruning/                                    everything else (every size's model, full log)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

RATIO=""; EPOCHS=10; MAX_STEPS=""; DRY=0; TEST=1; ZIP="ADEChallengeData2016.zip"; STEP=1000; SIZE=""; START=1000; MAXIMG=""; FRESH=""; BATCH=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ratio)      RATIO="${2:?--ratio needs a value}"; shift 2 ;;
    --epochs)     EPOCHS="${2:?--epochs needs a value}"; shift 2 ;;
    --step)       STEP="${2:?--step needs a value}"; shift 2 ;;
    --size)       SIZE="${2:?--size needs a value, e.g. 10000}"; shift 2 ;;
    --start)      START="${2:?--start needs a value, e.g. 3000}"; shift 2 ;;
    --max-images) MAXIMG="${2:?--max-images needs a value, e.g. 18000}"; shift 2 ;;
    --max-steps)  MAX_STEPS="${2:?--max-steps needs a value}"; shift 2 ;;
    --zip)        ZIP="${2:?--zip needs a path}"; shift 2 ;;
    --no-test)    TEST=0; shift ;;
    --fresh)      FRESH=1; shift ;;
    --batch)      BATCH="${2:?--batch needs a value: 1, 2, 4 or 8}"; shift 2 ;;
    --dry-run)    DRY=1; shift ;;
    -h|--help)    sed -n '2,45p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (see --help)" >&2; exit 1 ;;
  esac
done
[[ -n "$RATIO" ]] || { echo "--ratio is required, e.g. --ratio 0.68 or --ratio auto" >&2; exit 1; }
if [[ "$RATIO" == "auto" ]]; then   # the ratio chosen by the Jetson latency sweep
  [[ -s output/pruning/pruning_target.txt ]] || { echo "output/pruning/pruning_target.txt not found: pass --ratio 0.68" >&2; exit 1; }
  RATIO="$(head -n 1 output/pruning/pruning_target.txt | tr -d '[:space:]')"
  echo "Pruning ratio from output/pruning/pruning_target.txt: $RATIO"
fi

# prune.py names files segformer_b2_prunedNN, NN = round(ratio * 100), two digits
NN=$(python3 -c "import sys; print(f'{int(round(float(sys.argv[1]) * 100)):02d}')" "$RATIO")
MODEL_DIR="model"                       # final model only
OUT="output/pruning"                    # working files (git-ignored)
RES="results/pruning"                   # requested metrics and runtime (tracked)
MET="results"                           # pruning metrics of the chosen ratio and image lists (tracked)
HELDOUT="$MET/subset_heldout_2000.txt"
PRUNED="$OUT/models/segformer_b2_pruned$NN.torchscript.pt"
TUNED="$MODEL_DIR/segformer_b2_pruned${NN}_ft"
LOG="$OUT/std_out_prune_finetune.txt"
RUNTIME="$RES/segformer_b2_pruned${NN}_runtime.csv"   # minutes per pipeline step
DEVICE="$(python3 -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')" 2>/dev/null || echo unknown)"

BASE_LIST="$MET/subset_train_1000.txt"
[[ -n "$SIZE" ]] && { START="$SIZE"; MAXIMG="$SIZE"; }   # --size N: a single training set of N images
FIRST="$MET/subset_train_$START.txt"
FT_EXTRA=(--epochs "$EPOCHS" --model-dir "$MODEL_DIR" --list "$FIRST" --step "$STEP" --zip "$ZIP")
[[ -n "$MAXIMG" ]] && FT_EXTRA+=(--max-images "$MAXIMG")
[[ -n "$FRESH" ]] && FT_EXTRA+=(--fresh)
case "$BATCH" in 1|2|4|8) ;; *) echo "--batch must be 1, 2, 4 or 8 (effective batch stays 8)" >&2; exit 1 ;; esac
FT_EXTRA+=(--batch-size "$BATCH" --accumulate $((8 / BATCH)))   # images per weight update stays 8
EVAL_EXTRA=()
if [[ -n "$MAX_STEPS" ]]; then          # smoke run: few images, nothing written to model/ or results/
  FT_EXTRA+=(--max-steps "$MAX_STEPS" --eval-limit 50); EVAL_EXTRA=(--eval-limit 50); TEST=0
  [[ -z "$SIZE" ]] && FT_EXTRA+=(--max-images $((START + STEP)))   # smoke run: at most two rounds (the later flag wins)
  TUNED="$OUT/smoke/models/segformer_b2_pruned${NN}_ft"
  RUNTIME="$OUT/smoke/segformer_b2_pruned${NN}_runtime.csv"
fi

make_lists() {  # the validation set (disjoint from existing training lists) and the first training set.
  # Existing lists are kept as they are (--reuse); their images are still copied out of the zip.
  # finetune.py makes the larger training lists itself as it grows.
  local existing=()
  for f in "$MET"/subset_train_*.txt; do [[ -f "$f" ]] && existing+=("$f"); done
  python3 training/prune.py subset --zip "$ZIP" --size 2000 --seed 0 --list "$HELDOUT" --reuse --exclude "${existing[@]}"
  python3 training/prune.py subset --zip "$ZIP" --size 1000 --seed 0 --list "$BASE_LIST" --reuse --exclude "$HELDOUT"
  if [[ "$START" != 1000 ]]; then   # first training set: keeps the 1,000, adds the rest, never the validation set
    python3 training/prune.py subset --zip "$ZIP" --size "$START" --seed 0 --list "$FIRST" --reuse \
      --exclude "$HELDOUT" --include "$BASE_LIST"
  fi
}

copy_metrics() {   # prune.py writes pruning_metrics_NN.* into $OUT; keep a copy in $MET
  cp "$OUT/pruning_metrics_$NN.txt" "$OUT/pruning_metrics_$NN.csv" "$MET/"
}

step() {  # step "<title>" cmd...   (wall-clock time of every step goes to $RUNTIME)
  local title="$1"; shift
  echo; echo "=== $title"; echo "+ $*"
  [[ "$DRY" -eq 1 ]] && return 0
  local start=$SECONDS
  "$@"
  mkdir -p "$(dirname "$RUNTIME")"
  [[ -s "$RUNTIME" ]] || echo "date_utc,step,seconds,minutes,device" > "$RUNTIME"
  awk -v d="$(date -u +%Y-%m-%dT%H:%MZ)" -v t="$(echo "$title" | sed 's/^ *//')" -v s=$((SECONDS - start)) \
      -v g="$DEVICE" 'BEGIN { printf "%s,\"%s\",%d,%.1f,\"%s\"\n", d, t, s, s / 60, g }' >> "$RUNTIME"
}

run() {
  step "1/6 image lists (training sets, validation set)"  make_lists
  step "2/6 unpruned original on the validation set (reference)" \
       python3 training/finetune.py "$MODEL_DIR/segformer_b2.torchscript.pt" --eval-only "${EVAL_EXTRA[@]}"
  step "3/6 prune to $RATIO"                         python3 training/prune.py prune --ratios "$RATIO" \
                                                       --output-dir "$OUT/models" --metrics-dir "$OUT"
  step "    keep the pruning metrics"                copy_metrics
  step "4/6 fine-tune $([[ -n "$SIZE" ]] && echo "on $SIZE training images" || echo "from $START, growing by $STEP${MAXIMG:+ up to $MAXIMG}")"  python3 training/finetune.py "$PRUNED" "${FT_EXTRA[@]}"
  step "5/6 export the kept model to ONNX"           python3 training/export.py "$TUNED.torchscript.pt"
  if [[ "$TEST" -eq 1 ]]; then
    step "6/6 final score on the test set (official ADE20K validation, once)" \
         python3 training/finetune.py "$TUNED.pth" --eval-only --eval-on test
  else
    echo; echo "=== 6/6 test set skipped (--no-test or smoke run)"
  fi
  echo; echo "Done. Model for the Jetson:  $TUNED.onnx (+ .pth)"
  echo "Metrics and runtime:          $MET/pruning_metrics_$NN.*, $RES/"
  echo "Working files and full log:   $OUT/"
}

if [[ "$DRY" -eq 1 ]]; then
  run
else
  mkdir -p "$OUT"
  { echo; echo "##### run_pipeline.sh --ratio $RATIO --epochs $EPOCHS --step $STEP $(date -u +%Y-%m-%dT%H:%MZ)"; } >> "$LOG"
  run 2>&1 | tee -a "$LOG"
fi
