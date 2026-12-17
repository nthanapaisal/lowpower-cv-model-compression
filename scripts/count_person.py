#!/usr/bin/env python3
"""Count how many images in each set contain the person class (ADE20K label 13).

Run from the repo root (where ADEChallengeData2016.zip and results/ are):
    python3 scripts/count_person.py
    python3 scripts/count_person.py --zip path/to/ADEChallengeData2016.zip

Reads the annotation PNGs straight from the zip (nothing is extracted).
Sets:
    training set (fine-tuning)   results/pruning-finetuning/subset_train_15000.txt
    validation set (held-out)    results/pruning-finetuning/subset_heldout_2000.txt
    test set (official val)      every image in annotations/validation/
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

PERSON = 13  # ADE20K annotation label for "person" (model output index 12)


def stems(list_file):
    out = []
    for line in Path(list_file).read_text().split():
        out.append(Path(line.split(",")[0]).stem)
    return out


def count(zf, members, name):
    n = with_person = 0
    person_px = labeled_px = 0
    share = []  # person pixels / labeled pixels, per image that has a person
    for m in members:
        a = np.array(Image.open(io.BytesIO(zf.read(m))))
        p = int((a == PERSON).sum())
        lab = int((a > 0).sum())
        n += 1
        person_px += p
        labeled_px += lab
        if p:
            with_person += 1
            share.append(p / max(lab, 1))
    med = 100 * float(np.median(share)) if share else 0.0
    print(f"{name:<34} {n:>6} {with_person:>7} {100 * with_person / max(n, 1):>6.1f}%"
          f" {100 * person_px / max(labeled_px, 1):>8.2f}% {med:>9.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="ADEChallengeData2016.zip")
    ap.add_argument("--results", default="results/pruning-finetuning")
    args = ap.parse_args()

    zf = zipfile.ZipFile(args.zip)
    names = zf.namelist()
    train = {Path(m).stem: m for m in names if "/annotations/training/" in m and m.endswith(".png")}
    val = sorted(m for m in names if "/annotations/validation/" in m and m.endswith(".png"))

    print(f"{'set':<34} {'images':>6} {'person':>7} {'share':>7} {'px share':>9} {'median px':>10}")
    lists = sorted(Path(args.results).glob("subset_train_*.txt"),
                   key=lambda p: int(p.stem.rsplit("_", 1)[1]))
    for f in lists:
        count(zf, [train[s] for s in stems(f)], f"training set ({f.stem.rsplit('_', 1)[1]})")
    held = Path(args.results) / "subset_heldout_2000.txt"
    if held.is_file():
        count(zf, [train[s] for s in stems(held)], "validation set (held-out 2000)")
    count(zf, val, "test set (official val)")
    print("\nperson = images with at least one person pixel; px share = person pixels / labeled pixels"
          " over the whole set; median px = median person share in images that contain a person")


if __name__ == "__main__":
    main()
