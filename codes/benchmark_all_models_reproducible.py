#!/usr/bin/env python3
"""Five-repeat reproducible FP32 resource benchmark for all full-tuned models."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pynvml
import torch
import ultralytics

from benchmark_candidate_models_reproducible import (
    NvmlMonitor,
    model_metadata,
    run_once,
    sha256,
    stable_idle,
    validation_image,
    wait_for_cooldown,
    write_csv,
)
from benchmark_full_tuned_families import select_runs


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "organized_tuned_models/comparison/all_models_reproducible_benchmark"


def save_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if rows:
        write_csv(path, rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--min-rest", type=float, default=10.0)
    parser.add_argument("--cooldown-tolerance-w", type=float, default=3.0)
    parser.add_argument("--cooldown-consecutive", type=int, default=10)
    parser.add_argument("--cooldown-timeout", type=float, default=120.0)
    parser.add_argument("--fresh", action="store_true",
                        help="Archive prior runtime CSVs and run every repetition again")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)

    selected = select_runs()
    models = {
        ("YOLO11s_80class" if str(item["dataset"]) == "All" else str(item["dataset"])):
        Path(item["checkpoint"])
        for item in selected
    }
    family = {
        ("YOLO11s_80class" if str(item["dataset"]) == "All" else str(item["dataset"])):
        str(item["family"])
        for item in selected
    }
    image_path, image = validation_image()
    metadata_path = OUT / "model_architecture_metadata.csv"
    if metadata_path.is_file():
        metadata = pd.read_csv(metadata_path).to_dict("records")
    else:
        metadata = []
        for index, (name, checkpoint) in enumerate(models.items(), 1):
            print(f"Metadata [{index}/{len(models)}] {name}", flush=True)
            row = model_metadata(name, checkpoint)
            row["family"] = family[name]
            metadata.append(row)
        write_csv(metadata_path, metadata)

    raw_path = OUT / "runtime_raw_repeats.csv"
    if args.fresh and raw_path.is_file():
        archive = OUT / ("archive_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        archive.mkdir()
        for filename in ("runtime_raw_repeats.csv", "runtime_summary.csv",
                         "family_runtime_macro_averages.csv", "environment.json"):
            source = OUT / filename
            if source.is_file():
                shutil.copy2(source, archive / filename)
        raw_path.unlink()
        print(f"Archived previous benchmark to {archive}", flush=True)
    raw = pd.read_csv(raw_path).to_dict("records") if raw_path.is_file() else []
    completed = {(str(row["model"]), int(row["repeat"])) for row in raw}
    monitor = NvmlMonitor()
    driver_version = pynvml.nvmlSystemGetDriverVersion()
    names = list(models)
    try:
        print("Measuring unloaded GPU baseline...", flush=True)
        unloaded_baseline_w, unloaded_baseline_sd_w = stable_idle(monitor)
        print(f"Unloaded baseline: {unloaded_baseline_w:.2f} +/- "
              f"{unloaded_baseline_sd_w:.2f} W", flush=True)
        for repeat in range(1, args.repeats + 1):
            shift = (repeat - 1) % len(names)
            order = names[shift:] + names[:shift]
            for position, name in enumerate(order, 1):
                if (name, repeat) in completed:
                    print(f"Reusing repeat={repeat} {name}", flush=True)
                    continue
                cooldown = wait_for_cooldown(
                    monitor, unloaded_baseline_w, args.min_rest,
                    args.cooldown_tolerance_w, args.cooldown_consecutive,
                    args.cooldown_timeout,
                )
                print(f"Run repeat={repeat}/{args.repeats} position={position}/{len(order)}", flush=True)
                row = run_once(name, models[name], image, monitor, repeat,
                               args.warmup, args.iterations, cooldown)
                row["family"] = family[name]
                raw.append(row)
                save_rows(raw_path, raw)
    finally:
        monitor.close()

    numeric = [
        "latency_ms", "fps", "idle_power_w", "running_power_w", "net_power_w",
        "peak_power_w", "gross_energy_j_per_image", "net_energy_j_per_image",
        "peak_allocated_vram_mib", "peak_reserved_vram_mib",
        "peak_device_used_vram_mib",
    ]
    meta_by_name = {str(row["model"]): row for row in metadata}
    summary: list[dict[str, object]] = []
    for name in names:
        members = [row for row in raw if str(row["model"]) == name]
        row = dict(meta_by_name[name])
        row["completed_repeats"] = len(members)
        row["requested_repeats"] = args.repeats
        for key in numeric:
            values = [float(member[key]) for member in members]
            row[f"{key}_mean"] = statistics.mean(values)
            row[f"{key}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
            row[f"{key}_median"] = statistics.median(values)
        summary.append(row)
    write_csv(OUT / "runtime_summary.csv", summary)

    family_rows: list[dict[str, object]] = []
    summary_frame = pd.DataFrame(summary)
    for family_name, group in summary_frame.groupby("family", sort=False):
        row: dict[str, object] = {"family": family_name, "models": len(group)}
        for key in numeric:
            row[f"model_macro_mean_{key}"] = group[f"{key}_mean"].mean()
        family_rows.append(row)
    write_csv(OUT / "family_runtime_macro_averages.csv", family_rows)

    environment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(), "platform": platform.platform(),
        "python": platform.python_version(), "pytorch": torch.__version__,
        "pytorch_cuda": torch.version.cuda, "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0), "driver": driver_version,
        "image_path": str(image_path), "image_sha256": sha256(image_path),
        "image_shape_hwc": list(image.shape), "protocol": vars(args),
        "order_policy": "cyclic rotation per repeat", "power_sample_interval_s": 0.02,
        "unloaded_baseline_power_w": unloaded_baseline_w,
        "unloaded_baseline_power_sd_w": unloaded_baseline_sd_w,
        "cooldown_policy": (
            "After model unload/cache clear: minimum rest, then consecutive 0.5 s "
            "samples <= unloaded baseline + tolerance; bounded by timeout"
        ),
    }
    (OUT / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(f"Saved complete benchmark to {OUT}")


if __name__ == "__main__":
    main()
