#!/usr/bin/env python3
"""Repeat Accessories power benchmark after GPU preconditioning, with a control."""

import csv
import statistics
from pathlib import Path

import torch
from ultralytics import YOLO

from benchmark_full_tuned_families import (
    OUTPUT, PowerMonitor, benchmark, select_runs, validation_image,
)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    selected = {str(item["dataset"]): item for item in select_runs()}
    image = validation_image()
    accessories = selected["Accessories"]
    control = selected["Animals"]

    # The original Accessories pass ran first with a cold GPU. Exclude this
    # untimed preconditioning pass so all reported idle baselines reflect a
    # recently active GPU, matching the rest of the original family run.
    model = YOLO(str(accessories["checkpoint"]))
    model.model.float().to("cuda").eval()
    with torch.inference_mode():
        for _ in range(250):
            model.predict(source=image, imgsz=640, device=0, batch=1,
                          conf=0.25, iou=0.7, max_det=300, verbose=False)
    torch.cuda.synchronize()
    del model
    torch.cuda.empty_cache()

    monitor = PowerMonitor()
    rows = []
    try:
        for repeat, item in enumerate([accessories, control, accessories,
                                       control, accessories, control], 1):
            row = benchmark(item, image, monitor, warmup=30, iterations=500)
            row["repeat_order"] = repeat
            rows.append(row)
    finally:
        monitor.close()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT / "accessories_power_remeasurement.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ("Accessories", "Animals"):
        subset = [r for r in rows if r["dataset"] == name]
        print(name, "mean idle W", statistics.mean(r["idle_power_w"] for r in subset),
              "mean running W", statistics.mean(r["average_running_power_w"] for r in subset),
              "mean net W", statistics.mean(r["net_model_power_w"] for r in subset),
              "mean FPS", statistics.mean(r["fps"] for r in subset))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
