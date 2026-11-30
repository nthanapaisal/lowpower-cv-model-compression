#!/usr/bin/env python3
"""Copy a reproducible ADE20K training-image subset for TensorRT calibration.

Run from the project root:
    python3 training/calibration_data.py

The default seed and selection method match training/quantization.py. The
output directory can be copied to the Jetson and passed as --data-root.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=ROOT / "ade20k-scene-parse-150",
        help="ADE20K root containing images/training/",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "ade20k-calibration-1000",
        help="output data root to transfer to the Jetson",
    )
    parser.add_argument("--count", type=int, default=1000,
                        help="number of training images to select (default: 1000)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed; use the same seed as quantization.py")
    args = parser.parse_args()

    source_root = args.data_root.expanduser().resolve() / "images" / "training"
    output_root = args.output_dir.expanduser().resolve()
    output_images = output_root / "images" / "training"
    if not source_root.is_dir():
        parser.error(f"ADE20K training images not found: {source_root}")

    images = sorted(
        path for path in source_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if args.count < 1 or args.count > len(images):
        parser.error(f"Requested {args.count} images; found {len(images)} under {source_root}")
    if output_root.exists() and any(output_root.iterdir()):
        parser.error(f"Output directory is not empty: {output_root}; choose a new directory")

    random.Random(args.seed).shuffle(images)
    selected = images[:args.count]
    output_images.mkdir(parents=True, exist_ok=True)
    for image in selected:
        target = output_images / image.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, target)

    manifest = output_root / "selection.txt"
    manifest.write_text(
        "".join(f"{image.relative_to(source_root).as_posix()}\n" for image in selected),
        encoding="utf-8",
    )
    print(f"Selected and copied {len(selected)} ADE20K training images.")
    print(f"Calibration data root: {output_root}")
    print(f"Selection manifest: {manifest}")
    print(f"Use: python3 training/quantization.py --data-root {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
