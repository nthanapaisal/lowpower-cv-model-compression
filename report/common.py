"""Shared loaders for the report scripts. Every value is read from a result file in this repo."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JETSON = ROOT / "results_jetson_final"            # final S0-S3 measurements (jetson-lpcv-04, 3 sessions)
PRUNE = ROOT / "results" / "pruning-finetuning"   # pruning, sweep and finetuning results
BASE = ROOT / "results"                           # Milestone 1 PyTorch FP32 baselines (jetson-lpcv-04)
CONFIGS = ["S0", "S1", "S2", "S3"]
ENGINES = {"S0": "s0_fp16", "S1": "s1_int8", "S2": "s2_fp16", "S3": "s3_int8"}


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summary():
    """{config: {metric: (mean, spread)}} from results_jetson_final/measurement_summary.csv."""
    out = {c: {} for c in CONFIGS}
    for r in rows(JETSON / "measurement_summary.csv"):
        cfg = r["model_name"].split()[0]
        if cfg in out and r["mean"]:
            out[cfg][r["metric"]] = (float(r["mean"]), float(r["spread"] or 0))
    return out


def sweep():
    """{ratio %: [P99 per session]} and {ratio %: P50} from the latency sweep CSVs (jetson-lpcv-02, FP32)."""
    p99, p50 = {}, {}
    for name in ["pruned_latency.csv", "pruned_latency_refine.csv", "pruned_latency_68_confirm.csv"]:
        for r in rows(PRUNE / "latency_sweep" / name):
            ratio = int(r["model"].split("pruned")[1].split(".")[0])
            p99[ratio] = [float(v) for v in r["p99_sessions_ms"].split()]
            p50[ratio] = float(r["p50_ms"])
    return p99, p50


def baselines():
    """{name: row} for the PyTorch FP32 models (B0, B1, B2 and B2 at smaller inputs)."""
    out = {}
    for name in ["baseline_results.csv", "b2_resolutions.csv"]:
        for r in rows(BASE / name):
            out[r["model_name"]] = r
    return out


def layer_counts(cfg):
    """Compute-layer precision counts from the TensorRT layer report of one engine."""
    rs = rows(JETSON / "engine_precision" / f"{ENGINES[cfg]}.layers.csv")
    reformat = [r for r in rs if r["is_reformat"] == "True"]
    sigwait = [r for r in rs if r["is_reformat"] == "False" and r["type"] in ("signal", "wait")]
    compute = [r for r in rs if r["is_reformat"] == "False" and r["type"] not in ("signal", "wait")]
    prec = {p: sum(r["output_precision"] == p for r in compute) for p in ("FP16", "INT8", "FP32")}
    build = json.loads((ROOT / "model_jetson" / f"{ENGINES[cfg]}.build.json").read_text())
    return dict(all=len(rs), reformat=len(reformat), sigwait=len(sigwait), compute=len(compute),
                build_s=build["engine_build_seconds"], **prec)
