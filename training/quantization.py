#!/usr/bin/env python3
"""Build engines for one SegFormer-B2 ONNX per run via modified_lab1_trt.py.

Run the baseline now and the pruned model when its ONNX is ready:
    python3 training/quantization.py --model baseline
    python3 training/quantization.py --model pruned

Each run builds FP16 and INT8 engines for its selected ONNX and writes the
helper's per-layer precision report for both engines.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


SCRIPT_DIR = Path(__file__).resolve().parent
# Support both the repository layout (training/quantization.py) and the
# flattened Jetson layout where this script sits beside model/.
ROOT = SCRIPT_DIR if (SCRIPT_DIR / "model").is_dir() else SCRIPT_DIR.parent
MODEL_DIR = ROOT / "model"
HELPER = Path(__file__).resolve().parent / "modified_lab1_trt.py"
MODEL_RUNS = {
    "baseline": (MODEL_DIR / "segformer_b2.onnx", ("S0", "S1")),
    "pruned": (MODEL_DIR / "segformer_b2_pruned68_ft.onnx", ("S2", "S3")),
}
PRECISIONS = {"S0": "fp16", "S1": "int8", "S2": "fp16", "S3": "int8"}


def run_helper(arguments: list[str]) -> None:
    subprocess.run([sys.executable, str(HELPER), *arguments], check=True)


def format_duration(seconds: float) -> str:
    minutes, remainder = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{remainder:05.2f}"
    return f"{minutes:02d}:{remainder:05.2f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_RUNS), default="baseline",
                        help="build baseline S0/S1 or pruned S2/S3 (default: baseline)")
    parser.add_argument("--onnx", type=Path,
                        help="override the selected model's default ONNX file")
    parser.add_argument("--preprocessing", type=Path, default=MODEL_DIR / "preprocessing.json",
                        help="SegFormer preprocessing metadata for INT8 calibration")
    parser.add_argument("--data-root", type=Path, default=ROOT / "ade20k-scene-parse-150",
                        help="ADE20K root containing images/training/")
    parser.add_argument("--calibration-images", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--recalibrate", action="store_true",
                        help="ignore the existing INT8 calibration cache and recalibrate")
    args = parser.parse_args()

    if args.calibration_images < 1:
        parser.error("--calibration-images must be positive")
    if not HELPER.is_file():
        parser.error(f"Adapted TensorRT helper not found: {HELPER}")

    default_onnx, stages = MODEL_RUNS[args.model]
    onnx_path = (args.onnx or default_onnx).expanduser().resolve()
    if not onnx_path.is_file():
        parser.error(f"ONNX model not found: {onnx_path}")
    data_root = args.data_root.expanduser().resolve()
    preprocessing = args.preprocessing.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    # Validate the selected ONNX and calibration inputs before building either
    # engine, so missing INT8 data cannot leave a half-complete stage pair.
    run_build_seconds = 0.0
    for stage in stages:
        precision = PRECISIONS[stage]
        check_args = [
            "check", "--onnx", str(onnx_path), "--precision", precision,
            "--data-root", str(data_root), "--preprocessing", str(preprocessing),
            "--calibration-images", str(args.calibration_images), "--seed", str(args.seed),
        ]
        print(f"[{stage}] checking {onnx_path.name} for {precision.upper()} build", flush=True)
        try:
            run_helper(check_args)
        except subprocess.CalledProcessError as exc:
            print(f"Preflight failed for {stage} (helper exit code {exc.returncode}).", file=sys.stderr)
            return exc.returncode or 1

    manifest_path = output_dir / "quantization_manifest.json"
    manifest = {"stages": {}}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("stages", {})
    manifest["stages"].pop("S4", None)

    run_started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_started_clock = time.perf_counter()
    for stage in stages:
        precision = PRECISIONS[stage]
        engine_path = output_dir / f"{stage.lower()}_{precision}.engine"
        build_args = [
            "build", "--onnx", str(onnx_path), "--precision", precision,
            "--out", str(engine_path), "--data-root", str(data_root),
            "--preprocessing", str(preprocessing),
            "--calibration-images", str(args.calibration_images), "--seed", str(args.seed),
        ]
        if args.recalibrate and precision == "int8":
            build_args.append("--recalibrate")

        print(f"[{stage}] building {precision.upper()} engine", flush=True)
        build_started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        build_started = time.perf_counter()
        try:
            run_helper(build_args)
        except subprocess.CalledProcessError as exc:
            elapsed = time.perf_counter() - build_started
            run_build_seconds += elapsed
            print(f"[{stage}] engine build failed after {format_duration(elapsed)} "
                  f"({elapsed:.2f} s; helper exit code {exc.returncode}).", file=sys.stderr)
            return exc.returncode or 1
        elapsed = time.perf_counter() - build_started
        run_build_seconds += elapsed
        build_finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(f"[{stage}] engine build completed in {format_duration(elapsed)} ({elapsed:.2f} s).",
              flush=True)

        build_info_path = engine_path.with_suffix(".build.json")
        build_info = json.loads(build_info_path.read_text(encoding="utf-8"))
        build_info["engine_build_seconds"] = round(elapsed, 3)
        build_info["engine_build_started_at_utc"] = build_started_at
        build_info["engine_build_finished_at_utc"] = build_finished_at
        build_info_path.write_text(json.dumps(build_info, indent=2) + "\n", encoding="utf-8")

        layer_report = engine_path.with_suffix(".layers.csv")
        try:
            run_helper(["layers", "--engine", str(engine_path), "--csv", str(layer_report)])
        except subprocess.CalledProcessError as exc:
            print(f"[{stage}] engine built, but layer inspection failed "
                  f"(helper exit code {exc.returncode}).", file=sys.stderr)
            return exc.returncode or 1

        manifest["stages"][stage] = {
            "source_onnx": str(onnx_path),
            "engine": str(engine_path),
            "precision": precision,
            "build_info": str(build_info_path),
            "layer_report_csv": str(layer_report),
            "calibration_images": build_info["calibration_count"],
            "engine_build_seconds": round(elapsed, 3),
        }
        print(f"[{stage}] layer report: {layer_report}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    run_finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["last_build_run"] = {
        "model": args.model,
        "source_onnx": str(onnx_path),
        "stages": list(stages),
        "started_at_utc": run_started_at,
        "finished_at_utc": run_finished_at,
        "total_elapsed_seconds": round(time.perf_counter() - run_started_clock, 3),
        "total_engine_build_seconds": round(run_build_seconds, 3),
    }
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"Total TensorRT engine build time for this run: "
          f"{format_duration(run_build_seconds)} ({run_build_seconds:.2f} s)")
    print(f"Build manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
