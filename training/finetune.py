#!/usr/bin/env python3
"""Fine-tune a pruned SegFormer-B2, growing the training set until the validation set says stop.

Pruning lowers the mIoU; this retrains the pruned model so the surviving
channels take over the lost work. It trains the TorchScript file that
prune.py writes, so it needs PyTorch only (no Transformers): it runs on a
GPU machine (Colab) or on a Jetson training board.

Three image sets, kept apart so the final number is honest:
    training set    ADE20K train images the model learns from: results/subset_train_1000.txt, then
                    _2000.txt, _3000.txt, ... made as needed (nested: each holds the one before it)
    validation set  2,000 other ADE20K train images, never trained on: results/subset_heldout_2000.txt.
                    Every before/after score and every choice below is made on it.
    test set        the official 2,000 ADE20K validation images. Scored once, on the final
                    model, after every choice is fixed (--eval-only --eval-on test).

    # grow the training set; keeps the best model as model/segformer_b2_pruned68_ft.*
    python3 training/finetune.py output/pruning/models/segformer_b2_pruned68.torchscript.pt --model-dir model
    # score any model on the validation set (e.g. the unpruned original, as the reference)
    python3 training/finetune.py model/segformer_b2.torchscript.pt --eval-only
    # the one final score on the test set
    python3 training/finetune.py model/segformer_b2_pruned68_ft.pth --eval-only --eval-on test

Growth rule (fixed before any run, validation set only). Start with --list (1000 images) and add
--step (1000) more each time, with no fixed cap; the next list keeps every image of the one before
and adds a stratified sample of unused training images (needs ADEChallengeData2016.zip). Every size
starts from the same pruned model, with the same epochs and settings. After each size:
    validation mIoU >= --target (43.81)               -> stop, target reached
    gain over the previous size < --min-gain (1.0 pt) -> stop, plateau: more data is not helping
    no unused training images left (or --max-images)  -> stop
The model kept is the one with the highest validation mIoU (the smaller set on a tie).

Training settings: 10 epochs, batch size 1 with gradients accumulated over 8 images
(the Jetson's memory allows only batch 1-2 at 512x512), AdamW at 6e-5 with linear decay.
Preprocessing matches the evaluation: images are scaled to [0, 1] and normalized
with the mean and std in preprocessing.json; labels 1-150 become classes 0-149
and 0 ("other") is ignored. Training adds random scaling (0.5-2.0x), a random
512x512 crop and horizontal flips. BatchNorm and dropout stay as they were
traced (inference mode), which keeps BatchNorm statistics stable at batch 1.
Scores reuse baseline/baseline.py (the code evaluate.py runs on the Jetson), so they are
computed exactly as evaluate.py computes them: Top-1 pixel accuracy, correct/total labeled
pixels, mIoU, and the IoU of the person class.

Writes (<name> = the pruned model's name, e.g. segformer_b2_pruned68):
    <model-dir>/<name>_ft.torchscript.pt, .pth        the kept model (export.py makes the ONNX)
    results/pruning/<name>_ft_eval.csv                 validation scores: before, and after each size
    results/pruning/<name>_ft_sizes.csv                per size: runtime, validation mIoU, gain, decision
    results/pruning/<name>_ft_log.csv                  loss and minutes per epoch of the kept run, GPU
    results/pruning/<name>_ft_summary.csv              validation set: mIoU and person IoU of base, pruned,
                                                       pruned + fine-tuned (every row also has Top-1)
    results/pruning/<model>_test.csv                   the one test-set score (--eval-on test)
    output/pruning/models/<name>_ft<N>.*               the model trained on N images, for every size
    output/pruning/<name>_ft<N>_log.csv                its per-epoch log
Timing runs (--max-steps) write to output/pruning/smoke/ and never touch model/ or results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR.parent
DEFAULT_DATA = REPO_DIR / "ade20k-scene-parse-150"
RESULTS_DIR = REPO_DIR / "results" / "pruning"   # requested metrics and runtime (tracked)
OUTPUT_DIR = REPO_DIR / "output" / "pruning"     # working files (git-ignored)
DEFAULT_LIST = REPO_DIR / "results" / "subset_train_1000.txt"
HELDOUT_LIST = REPO_DIR / "results" / "subset_heldout_2000.txt"
NUM_CLASSES = 150
PERSON = 12        # "person" (SceneParse150 label 13), the class that matters for a security camera
IGNORE = 255
SIZE = 512


def find_data_root(path: Path) -> Path:
    for candidate in (path, path / "ADEChallengeData2016"):
        if (candidate / "images" / "training").is_dir() and (candidate / "annotations" / "training").is_dir():
            return candidate
    raise SystemExit(f"No images/training and annotations/training under {path}. "
                     "Run `python3 training/prune.py subset` or pass --data.")


def read_names(path: Path) -> list[str]:
    if not path.is_file():
        raise SystemExit(f"Image list {path} not found. Lists come from `python3 training/prune.py subset`.")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_pairs(root: Path, names: list[str]) -> list[tuple[Path, Path]]:
    pairs = [(root / "images" / "training" / n, root / "annotations" / "training" / (Path(n).stem + ".png"))
             for n in names]
    missing = [str(p) for pair in pairs for p in pair if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} listed files are missing; first: {missing[0]}")
    return pairs


def training_pairs(root: Path, list_path: Path, heldout: set[str]) -> list[tuple[Path, Path]]:
    names = read_names(list_path)
    leaked = [n for n in names if "_val_" in n or "validation" in n]
    if leaked:
        raise SystemExit(f"{len(leaked)} names in {list_path} look like test-set images (first: {leaked[0]}). "
                         "The official validation images are the test set, never for fine-tuning.")
    shared = sorted(set(names) & heldout)
    if shared:
        raise SystemExit(f"{len(shared)} images in {list_path} are also in the validation set "
                         f"(first: {shared[0]}). The two sets must not overlap.")
    return image_pairs(root, names)


def load_preprocessing(model_path: Path) -> dict:
    for candidate in (model_path.parent / "preprocessing.json", REPO_DIR / "model" / "preprocessing.json"):
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise SystemExit("preprocessing.json not found next to the model. Run load_model.py or prune.py first.")


def to_class_ids(mask: np.ndarray) -> np.ndarray:
    """SceneParse150: 0 = other (ignored), 1..150 = classes; the model predicts 0..149."""
    labels = mask.astype(np.int64)
    if labels.ndim == 3:
        labels = labels[..., 0]
    labels = np.where(labels == 0, IGNORE, labels - 1)
    labels[(labels < 0) | (labels >= NUM_CLASSES)] = IGNORE
    return labels


class SubsetDataset(Dataset):
    def __init__(self, pairs, preprocessing: dict):
        self.pairs = pairs
        self.mean = np.asarray(preprocessing["image_mean"], dtype=np.float32)
        self.std = np.asarray(preprocessing["image_std"], dtype=np.float32)
        self.scale = float(preprocessing.get("rescale_factor", 1 / 255))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        from PIL import Image
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)
        side = int(SIZE * random.uniform(0.5, 2.0))
        image = image.resize((side, side), Image.BILINEAR)
        mask = mask.resize((side, side), Image.NEAREST)
        pixels = (np.asarray(image, dtype=np.float32) * self.scale - self.mean) / self.std
        pixels = torch.from_numpy(np.ascontiguousarray(pixels.transpose(2, 0, 1)))
        labels = torch.from_numpy(to_class_ids(np.asarray(mask)))
        if side < SIZE:
            pad = SIZE - side
            pixels = nn.functional.pad(pixels, (0, pad, 0, pad), value=0.0)
            labels = nn.functional.pad(labels, (0, pad, 0, pad), value=IGNORE)
        top, left = random.randint(0, pixels.shape[1] - SIZE), random.randint(0, pixels.shape[2] - SIZE)
        pixels, labels = pixels[:, top:top + SIZE, left:left + SIZE], labels[top:top + SIZE, left:left + SIZE]
        if random.random() < 0.5:
            pixels, labels = pixels.flip(-1), labels.flip(-1)
        return pixels.contiguous(), labels.contiguous()


class HeldOutSet:
    """The validation set (held-out training images) in the item format baseline.evaluate_accuracy reads."""

    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        from PIL import Image
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        with Image.open(mask_path) as mask_file:
            annotation = mask_file.copy()   # keep the indexed label values
        return {"image": image, "annotation": annotation}


def _processor_source(model_path: Path) -> str:
    """baseline._load_processor reads preprocessing.json next to the path it is given."""
    for candidate in (model_path, REPO_DIR / "model" / "segformer_b2.torchscript.pt"):
        if (candidate.parent / "preprocessing.json").is_file():
            return str(candidate)
    raise SystemExit("preprocessing.json not found next to the model or in model/.")


def evaluate(model, device, model_path: Path, stage: str, dataset_name: str, heldout_pairs, limit) -> dict:
    """Evaluate only, never train: Top-1 pixel accuracy, correct/total labeled pixels and mIoU.

    dataset_name "validation" = the held-out training images; "test" = the official ADE20K
    validation images. Reuses baseline/baseline.py so the numbers match evaluate.py.
    """
    sys.path.insert(0, str(REPO_DIR / "baseline"))
    import baseline as bl
    was_training = model.training
    model.eval()
    if dataset_name == "test":
        dataset = bl.load_evaluation_dataset(bl.DATASET_ID, num_images=limit or None)   # 0 = all 2,000
    else:
        dataset = HeldOutSet(heldout_pairs[:limit] if limit else heldout_pairs)
    processor = bl._load_processor(_processor_source(model_path))
    started = time.time()
    with torch.no_grad():
        result = bl.evaluate_accuracy(model, dataset, processor, device)
    seconds = time.time() - started
    model.train(was_training)
    confusion = result["confusion_matrix"]
    correct, total = int(confusion.trace()), int(confusion.sum())
    row = {"stage": stage, "model": model_path.name, "set": dataset_name, "images": result["num_images"],
           "top1_pixel_accuracy_percent": round(100.0 * correct / total, 3),
           "correct_pixels": correct, "labeled_pixels": total,
           "mean_iou_percent": round(float(result["mean_iou_percent"]), 3),
           "person_iou_percent": None if result["class_iou_percent"][PERSON] is None
           else round(float(result["class_iou_percent"][PERSON]), 3),
           "eval_minutes": round(seconds / 60, 2),
           "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    print(f"{dataset_name.capitalize()} set, {stage} ({row['images']} images): "
          f"Top-1 {row['top1_pixel_accuracy_percent']:.2f}%  (correct/total = {correct:,} / {total:,} labeled "
          f"pixels), mIoU {row['mean_iou_percent']:.2f}%, person IoU "
          f"{'n/a' if row['person_iou_percent'] is None else format(row['person_iou_percent'], '.2f') + '%'}"
          f"  [{row['eval_minutes']} min]", flush=True)
    return row


def write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(k for row in rows for k in row))   # every column, first-seen order
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_summary(results_dir: Path, base: str, evals: list[dict], kept_images: int) -> Path:
    """Validation set, three rows: unpruned original (base), pruned, pruned + fine-tuned (kept size)."""
    rows = []
    original = results_dir / "segformer_b2_eval_only.csv"      # written by --eval-only on the original
    if original.is_file():
        with original.open(newline="", encoding="utf-8") as stream:
            rows.append(dict(next(csv.DictReader(stream)), stage="base: unpruned original"))
    rows.append(dict(evals[0], stage="pruned, before fine-tuning"))
    after = next(r for r in evals if r["stage"] == f"after fine-tuning on {kept_images} images")
    rows.append(dict(after, stage=f"pruned + fine-tuned ({kept_images} training images, kept)"))
    keys = ["stage", "model", "set", "images", "mean_iou_percent", "person_iou_percent",
            "top1_pixel_accuracy_percent", "correct_pixels", "labeled_pixels", "eval_minutes"]
    rows = [{k: r.get(k) for k in keys} for r in rows]
    print("\nValidation set summary:\n  " + f"{'stage':<52}{'mIoU':>8}{'person IoU':>12}")
    for r in rows:
        print(f"  {r['stage']:<52}{float(r['mean_iou_percent']):>7.2f}%"
              f"{'n/a' if r['person_iou_percent'] in (None, '') else format(float(r['person_iou_percent']), '.2f') + '%':>12}")
    return write_csv(results_dir / f"{base}_ft_summary.csv", rows)


def save_outputs(model, stem: Path) -> list[Path]:
    """TorchScript and state dict of the fine-tuned model (ONNX is export.py's job)."""
    model.eval()
    written = [Path(f"{stem}.torchscript.pt"), Path(f"{stem}.pth")]
    cpu = model.to("cpu")
    torch.jit.save(cpu, str(written[0]))
    torch.save({"state_dict": cpu.state_dict(), "meta": {"fine_tuned": True}}, str(written[1]))
    return written


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng_state(device) -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}


def _set_rng_state(state: dict, device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def train_once(model_path: Path, pairs, preprocessing: dict, args, device, gpu: str, checkpoint: Path | None = None):
    """Fine-tune a fresh copy of the pruned model on `pairs`. Returns (model, log, seconds, images seen).

    With `checkpoint`, the model, optimizer, learning-rate schedule and random state are saved after every
    epoch; if that file already exists (the session ended mid-round), training continues after its last epoch.
    """
    model = torch.jit.load(str(model_path), map_location=device)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    print(f"Model {model_path.name}: {sum(p.numel() for p in parameters):,} trainable parameters on {device}. "
          f"Training images: {len(pairs)}.", flush=True)
    loader = DataLoader(SubsetDataset(pairs, preprocessing), batch_size=args.batch_size, shuffle=True,
                        drop_last=True, num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    images_per_epoch = len(loader) * args.batch_size
    total_images = args.max_steps or args.epochs * images_per_epoch
    total_updates = max(1, math.ceil(total_images / (args.batch_size * args.accumulate)))
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, 1 - step / total_updates))
    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE)

    log, seen, first_epoch, elapsed = [], 0, 1, 0.0
    if checkpoint is not None and checkpoint.is_file():
        saved = torch.load(str(checkpoint), map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        _set_rng_state(saved["rng"], device)
        log, seen, first_epoch, elapsed = saved["log"], saved["seen"], saved["epoch"] + 1, saved["elapsed"]
        print(f"Resuming from {checkpoint.name}: {saved['epoch']} of {args.epochs} epochs already done.", flush=True)
    started = time.time() - elapsed
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(first_epoch, args.epochs + 1):
        running, batches, epoch_start = 0.0, 0, time.time()
        for pixels, labels in loader:
            pixels, labels = pixels.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits = model(pixels)
            logits = nn.functional.interpolate(logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            loss = criterion(logits, labels)
            (loss / args.accumulate).backward()
            batches += 1
            seen += pixels.shape[0]
            if batches % args.accumulate == 0:
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
            running += loss.item()
            if seen in (args.batch_size * 5, args.batch_size * 20) or seen % 100 == 0:
                per_image = (time.time() - started) / seen
                print(f"  epoch {epoch} image {seen}/{total_images}  loss {running / batches:.3f}  "
                      f"{per_image:.2f} s/image  (about {per_image * images_per_epoch / 60:.0f} min per epoch, "
                      f"{per_image * total_images / 3600:.1f} h in total)", flush=True)
            if seen >= total_images:
                break
        if batches % args.accumulate:
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
        log.append({"epoch": epoch, "gpu": gpu, "images": seen, "train_loss": round(running / max(batches, 1), 4),
                    "epoch_minutes": round((time.time() - epoch_start) / 60, 2),
                    "total_minutes": round((time.time() - started) / 60, 2)})
        print(f"Epoch {epoch}: loss {log[-1]['train_loss']}, {log[-1]['epoch_minutes']} min", flush=True)
        if checkpoint is not None:   # written to a temporary file first, so a cut-off save never replaces a good one
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            partial = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "schedule": schedule.state_dict(), "rng": _rng_state(device), "epoch": epoch,
                        "seen": seen, "log": log, "elapsed": time.time() - started}, str(partial))
            partial.replace(checkpoint)
        if seen >= total_images:
            break
    return model, log, time.time() - started, seen


def decide(miou, previous, target: float, min_gain: float, can_grow: bool) -> tuple[bool, str]:
    """The growth rule: (stop?, reason). miou/previous are validation mIoU, previous None for the first size."""
    if miou is not None and miou >= target:
        return True, f"target reached ({miou:.2f}% >= {target:.2f}%)"
    if miou is not None and previous is not None and miou - previous < min_gain:
        return True, f"plateau: gain {miou - previous:+.2f} points < {min_gain:.2f}, more data is not helping"
    if not can_grow:
        return True, "training-set size limit reached (--max-images or all unused training images)"
    return False, "no evaluation (timing run): next size" if miou is None else \
        "below target and still improving: next size"


def next_list(args, size: int, previous: Path | None, heldout_list: Path) -> Path:
    """results/subset_train_<size>.txt: kept if it exists, else made (nested, disjoint from the validation set).

    Either way its images are copied out of the zip into --data.
    """
    import prune
    if not args.zip.is_file():
        raise SystemExit(f"{args.zip} not found: it is needed to make and extract training lists.")
    path = REPO_DIR / "results" / f"subset_train_{size}.txt"
    prune.run_subset(args.zip, size, args.seed, args.data, path, None, exclude=[heldout_list],
                     include=[previous] if previous else None, reuse=True)
    return path


def extract_list(args, path: Path) -> None:
    """Copy the images of an existing list out of the zip (a resumed run on a new machine needs them again)."""
    import prune
    if args.zip.is_file():
        prune.run_subset(args.zip, 0, args.seed, args.data, path, None, reuse=True)


def training_pool(args) -> int:
    """Number of ADE20K training images (from prune.py's cached class table)."""
    import prune
    images, _, complete = prune.class_presence(args.zip, "training", cache=args.data / ".presence_training.npz")
    if not complete:
        raise SystemExit("The class table of the training images is incomplete; run prune.py subset once.")
    return len(images)


def run_eval_only(args, device) -> None:
    if args.model.name.endswith(".torchscript.pt"):
        model = torch.jit.load(str(args.model), map_location=device)
    else:
        from prune import load_checkpoint
        model = load_checkpoint(args.model).to(device)
    name = args.model.name.split(".")[0]
    if args.eval_on == "test":
        out = RESULTS_DIR / f"{name}_test.csv"
        if out.is_file() and not args.force and not args.eval_limit:
            raise SystemExit(f"{out} already exists: the test set is scored once, on the final model, after every "
                             "choice is fixed. Re-scoring after changes turns it into a second validation set. "
                             "Use --force only if the earlier score was a mistake (and say so in the report).")
        if args.eval_limit:
            out = OUTPUT_DIR / "smoke" / out.name
        row = evaluate(model, device, args.model, "final", "test", None, args.eval_limit)
    else:
        heldout = image_pairs(find_data_root(args.data), read_names(args.eval_list))
        out = (OUTPUT_DIR / "smoke" if args.eval_limit else RESULTS_DIR) / f"{name}_eval_only.csv"
        row = evaluate(model, device, args.model, "evaluation only", "validation", heldout, args.eval_limit)
    print(f"Saved {write_csv(out, [row])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="pruned .torchscript.pt from prune.py (or any model with --eval-only)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder with images/ and annotations/")
    parser.add_argument("--list", type=Path, default=DEFAULT_LIST, help="first training set (1000 images)")
    parser.add_argument("--step", type=int, default=1000, help="training images added for each next size")
    parser.add_argument("--max-images", type=int, default=0,
                        help="optional upper limit on the training-set size (0 = every unused training image)")
    parser.add_argument("--zip", type=Path, default=REPO_DIR / "ADEChallengeData2016.zip",
                        help="ADE20K zip, for making the larger training lists")
    parser.add_argument("--eval-list", type=Path, default=HELDOUT_LIST,
                        help="validation set: held-out training images, never trained on")
    parser.add_argument("--target", type=float, default=43.81,
                        help="stop when validation mIoU reaches this (the project's 43.81%% floor)")
    parser.add_argument("--min-gain", type=float, default=1.0,
                        help="stop when the next size adds fewer mIoU points than this")
    parser.add_argument("--epochs", type=int, default=10, help="fixed for every training-set size")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulate", type=int, default=8, help="images per optimizer step = batch x this")
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many images (timing runs)")
    parser.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    parser.add_argument("--no-eval", action="store_true", help="skip the validation-set scores (timing runs)")
    parser.add_argument("--eval-limit", "--val-limit", type=int, default=0,
                        help="score only the first N images (quick checks; results go to output/pruning/smoke)")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="where the kept .pth/.torchscript.pt go (default: next to the input model)")
    parser.add_argument("--eval-only", action="store_true",
                        help="only score the given model (.torchscript.pt or .pth): no training")
    parser.add_argument("--eval-on", choices=["validation", "test"], default="validation",
                        help="with --eval-only: the held-out validation set, or the test set (once, final model)")
    parser.add_argument("--force", action="store_true", help="allow a second test-set score (see --eval-on)")
    parser.add_argument("--fresh", action="store_true",
                        help="discard an unfinished run saved in output/pruning/resume/ and start over")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.eval_only:
        run_eval_only(args, device)
        return
    if args.eval_on == "test":
        parser.error("--eval-on test is only for --eval-only on the final model")

    smoke = bool(args.max_steps or args.eval_limit)
    results_dir = OUTPUT_DIR / "smoke" if smoke else RESULTS_DIR
    work_dir = OUTPUT_DIR / "smoke" if smoke else OUTPUT_DIR
    root = find_data_root(args.data)
    heldout_names = read_names(args.eval_list) if not args.no_eval else []
    heldout = image_pairs(root, heldout_names) if heldout_names else []
    preprocessing = load_preprocessing(args.model)
    if (int(preprocessing["height"]), int(preprocessing["width"])) != (SIZE, SIZE):
        raise SystemExit("Expected a 512x512 model.")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    first = training_pairs(root, args.list, set(heldout_names))
    pool = training_pool(args) - len(heldout_names) if args.zip.is_file() else len(first)
    limit = min(pool, args.max_images) if args.max_images else pool
    print(f"Training device: {gpu}. Training set starts at {len(first)} images and grows by {args.step} "
          f"(up to {limit} unused training images); {args.epochs} epochs each. "
          f"Validation set: {len(heldout)} held-out images ({args.eval_list.name}).", flush=True)

    base = args.model.name.replace(".torchscript.pt", "")
    # Resume: the run's progress is kept in output/pruning/resume/ (finished rounds in a JSON file, the round in
    # progress in a checkpoint saved every epoch). Running the same command again continues where it stopped.
    resume_dir = work_dir / "resume"
    state_path = resume_dir / f"{base}_ft_state.json"
    config = {"model": args.model.name, "first_list": args.list.name, "validation_list": args.eval_list.name,
              "epochs": args.epochs, "step": args.step, "max_images": args.max_images, "target": args.target,
              "min_gain": args.min_gain, "lr": args.lr, "weight_decay": args.weight_decay,
              "effective_batch": args.batch_size * args.accumulate, "seed": args.seed,
              "eval_limit": args.eval_limit, "max_steps": args.max_steps, "no_eval": args.no_eval}
    if args.fresh and resume_dir.is_dir():
        shutil.rmtree(resume_dir)
        print("--fresh: earlier progress removed; starting from the first training set.", flush=True)
    if state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        saved = dict(state["config"])
        if "batch_size" in saved:   # older state files: only the effective batch (batch x accumulate) has to match
            saved["effective_batch"] = saved.pop("batch_size") * saved.pop("accumulate")
        if saved != config:
            changed = sorted(k for k in config if saved.get(k) != config[k])
            raise SystemExit(f"An unfinished run with different settings is saved in {resume_dir} "
                             f"(differs in: {', '.join(changed)}). Rerun with the same settings to continue it, "
                             "or add --fresh to discard it and start over.")
        evals, sizes, previous = state["evals"], state["sizes"], state["previous"]
        for row in sizes:          # rounds finished by older code: record the batch split they used
            row.setdefault("batch_size", state["config"].get("batch_size"))
            row.setdefault("accumulate", state["config"].get("accumulate"))
        if (args.batch_size, args.accumulate) != (state["config"].get("batch_size", args.batch_size),
                                                  state["config"].get("accumulate", args.accumulate)):
            print(f"Batch split changed to {args.batch_size} x {args.accumulate} (effective batch unchanged).",
                  flush=True)
        list_path = Path(state["next_list"])
        if not list_path.is_file():   # saved by a session cloned into another folder: same list name in results/
            list_path = REPO_DIR / "results" / list_path.name
        extract_list(args, list_path)
        pairs = training_pairs(root, list_path, set(heldout_names))
        print(f"Resuming an unfinished run: {len(sizes)} training-set size(s) already done "
              f"({', '.join(str(s['training_images']) for s in sizes) or 'none'}); next: {list_path.name}.", flush=True)
    else:
        evals = []
        if not args.no_eval:
            pruned = torch.jit.load(str(args.model), map_location=device)
            evals.append(evaluate(pruned, device, args.model, "before fine-tuning", "validation", heldout,
                                  args.eval_limit))
            del pruned
        sizes, previous, list_path, pairs = [], None, args.list, first

    def save_state(next_list: Path) -> None:
        resume_dir.mkdir(parents=True, exist_ok=True)
        partial = state_path.with_suffix(".tmp")
        partial.write_text(json.dumps({"config": config, "evals": evals, "sizes": sizes, "previous": previous,
                                       "next_list": str(next_list)}, indent=1), encoding="utf-8")
        partial.replace(state_path)

    save_state(list_path)
    done_already = bool(sizes) and sizes[-1].get("_stop")
    while not done_already:
        n = len(pairs)
        print(f"\n--- training set {len(sizes) + 1}: {n} images ({list_path.name})", flush=True)
        seed_everything(args.seed)     # same start for every size, so only the data differs
        checkpoint = resume_dir / f"{base}_ft{n}_checkpoint.pt"
        model, log, seconds, seen = train_once(args.model, pairs, preprocessing, args, device, gpu, checkpoint)
        stem = work_dir / "models" / f"{base}_ft{n}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        write_csv(work_dir / f"{stem.name}_log.csv", log)
        miou = None
        if not args.no_eval:
            after = evaluate(model, device, args.model, f"after fine-tuning on {n} images", "validation",
                             heldout, args.eval_limit)
            evals.append(after)
            miou = after["mean_iou_percent"]
        save_outputs(model, stem)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        stop, reason = decide(miou, previous, args.target, args.min_gain, can_grow=n + args.step <= limit)
        sizes.append({"training_images": n, "epochs": args.epochs, "gpu": gpu,
                      "batch_size": args.batch_size, "accumulate": args.accumulate,
                      "train_minutes": round(seconds / 60, 1), "seconds_per_image": round(seconds / max(seen, 1), 3),
                      "validation_miou_percent": miou,
                      "validation_person_iou_percent": None if args.no_eval else after["person_iou_percent"],
                      "gain_points": None if miou is None or previous is None else round(miou - previous, 3),
                      "decision": reason, "kept": False, "_stem": str(stem), "_log": log, "_stop": stop})
        write_csv(results_dir / f"{base}_ft_sizes.csv",            # kept up to date, in case the session ends
                  [{k: v for k, v in s.items() if not k.startswith("_")} for s in sizes])
        if evals:
            write_csv(results_dir / f"{base}_ft_eval.csv", evals)
        print(f"Decision after {n} images: {reason}", flush=True)
        if not stop:
            previous = miou
            list_path = next_list(args, n + args.step, list_path, args.eval_list)
            pairs = training_pairs(root, list_path, set(heldout_names))
        save_state(list_path)          # round finished: recorded before its checkpoint is removed
        checkpoint.unlink(missing_ok=True)
        if stop:
            break

    scored = [s for s in sizes if s["validation_miou_percent"] is not None]
    kept = max(scored, key=lambda s: (s["validation_miou_percent"], -s["training_images"])) if scored else sizes[-1]
    kept["kept"] = True
    model_dir = (work_dir / "models") if smoke else (args.model_dir or args.model.parent)
    model_dir.mkdir(parents=True, exist_ok=True)
    final = model_dir / f"{base}_ft"
    earlier = [Path(f"{final}{suffix}") for suffix in (".torchscript.pt", ".pth", ".onnx")]
    if not smoke and any(p.is_file() for p in earlier):   # never lose an earlier final model
        keep = OUTPUT_DIR / "previous" / time.strftime("%Y-%m-%d_%H%M%S")
        keep.mkdir(parents=True, exist_ok=True)
        for p in [p for p in earlier if p.is_file()] + [results_dir / f"{base}_ft{t}.csv" for t in ("_log", "_test")]:
            if p.is_file():
                shutil.copy2(p, keep / p.name)
        print(f"An earlier {final.name} model was found; copied it (and its log/test files) to {keep}", flush=True)
    kept_stem = Path(kept["_stem"])
    if not Path(f"{kept_stem}.pth").is_file():   # recorded by a session cloned into another folder
        kept_stem = work_dir / "models" / kept_stem.name
    for suffix in (".torchscript.pt", ".pth"):
        shutil.copy2(f"{kept_stem}{suffix}", f"{final}{suffix}")
    written = [write_csv(results_dir / f"{base}_ft_log.csv", kept["_log"]),
               write_csv(results_dir / f"{base}_ft_sizes.csv",
                         [{k: v for k, v in s.items() if not k.startswith("_")} for s in sizes])]
    if evals:
        written.append(write_csv(results_dir / f"{base}_ft_eval.csv", evals))
        written.append(write_summary(results_dir, base, evals, kept["training_images"]))

    print(f"\nKept: {kept['training_images']} training images"
          + (f", validation mIoU {kept['validation_miou_percent']:.2f}%" if kept["validation_miou_percent"] is not None
             else ""), flush=True)
    if kept["validation_miou_percent"] is not None and kept["validation_miou_percent"] < args.target:
        print(f"Target {args.target:.2f}% not reached on the validation set. Next options: distillation from the "
              "unpruned model, or a lower pruning ratio. Decide on the validation set, not the test set.", flush=True)
    for path in [Path(f"{final}.torchscript.pt"), Path(f"{final}.pth")] + written:
        print(f"Saved {path}")
    shutil.rmtree(resume_dir, ignore_errors=True)   # run complete: nothing left to resume


if __name__ == "__main__":
    main()
