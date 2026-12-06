#!/usr/bin/env python3
"""Matched FP32 predict() benchmark for fully tuned YOLO11n families and YOLO11s."""

from __future__ import annotations

import argparse
import csv
import gc
import re
import statistics
import threading
import time
from pathlib import Path

import cv2
import pandas as pd
import pynvml
import torch
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
OLD = ROOT / "runs/detect/Old"
OUTPUT = ROOT / "organized_tuned_models/comparison"
SPECIALISTS = {
    "Accessories", "Animals", "Appliances", "Electronics", "Food", "Furniture",
    "Indoor", "Kitchen", "Outdoor", "Person", "Sports", "Vehicles",
}


def metrics(run: Path) -> tuple[float, float, int]:
    frame = pd.read_csv(run / "results.csv")
    frame.columns = frame.columns.str.strip()
    index = frame["metrics/mAP50-95(B)"].idxmax()
    return (
        float(frame.loc[index, "metrics/mAP50(B)"]),
        float(frame.loc[index, "metrics/mAP50-95(B)"]),
        int(frame.loc[index, "epoch"]),
    )


def dataset_name(run: Path) -> str:
    args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")) or {}
    return Path(str(args.get("data", ""))).parent.name.capitalize()


def family_for(name: str) -> str | None:
    upper = name.upper()
    match = re.fullmatch(r"C(10|20|40)_\d+", upper)
    if match:
        return f"{match.group(1)}-class fully tuned"
    if name in SPECIALISTS:
        return "Class-specific fully tuned"
    return None


def select_runs() -> list[dict[str, object]]:
    candidates: dict[str, list[Path]] = {}
    for run in OLD.iterdir():
        if not (run / "args.yaml").is_file() or not (run / "results.csv").is_file():
            continue
        if not (run / "weights/best.pt").is_file():
            continue
        args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")) or {}
        if args.get("freeze") not in (None, 0, False):
            continue
        name = dataset_name(run)
        if family_for(name):
            candidates.setdefault(name, []).append(run)

    selected: list[dict[str, object]] = []
    for name, runs in sorted(candidates.items()):
        scored = [(metrics(run)[1], run) for run in runs]
        _, run = max(scored, key=lambda pair: pair[0])
        map50, map5095, epoch = metrics(run)
        selected.append({
            "family": family_for(name), "dataset": name, "run": run,
            "checkpoint": run / "weights/best.pt", "map50": map50,
            "map50_95": map5095, "best_epoch": epoch,
        })

    baseline = OLD / "All_backbone_frozen_v11s"
    map50, map5095, epoch = metrics(baseline)
    selected.append({
        "family": "YOLO11s (80-class fully tuned)", "dataset": "All",
        "run": baseline, "checkpoint": baseline / "weights/best.pt",
        "map50": map50, "map50_95": map5095, "best_epoch": epoch,
    })
    return selected


class PowerMonitor:
    def __init__(self, interval: float = 0.02):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval = interval
        self.samples: list[float] = []
        self.running = False
        self.thread: threading.Thread | None = None

    def read(self) -> float:
        return pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def _loop(self) -> None:
        while self.running:
            self.samples.append(self.read())
            time.sleep(self.interval)

    def start(self) -> None:
        self.samples = []
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread:
            self.thread.join()

    def close(self) -> None:
        pynvml.nvmlShutdown()


def validation_image() -> object:
    data = yaml.safe_load((ROOT / "datasets/All/dataset.yaml").read_text(encoding="utf-8"))
    base = Path(data.get("path", ROOT / "datasets/All"))
    if not base.is_absolute():
        base = ROOT / "datasets/All" / base
    val = Path(str(data["val"]))
    val = val if val.is_absolute() else base / val
    paths: list[Path] = []
    if val.is_file() and val.suffix == ".txt":
        for line in val.read_text(encoding="utf-8").splitlines():
            path = Path(line.strip())
            paths.append(path if path.is_absolute() else val.parent / path)
    elif val.is_dir():
        for suffix in ("*.jpg", "*.jpeg", "*.png"):
            paths.extend(val.rglob(suffix))
    for path in paths:
        image = cv2.imread(str(path))
        if image is not None:
            return image
    raise FileNotFoundError(f"No readable validation image resolved from {val}")


def cool_and_measure_idle(monitor: PowerMonitor, timeout: float = 45.0) -> float:
    torch.cuda.empty_cache()
    end = time.monotonic() + timeout
    recent: list[float] = []
    while time.monotonic() < end:
        recent.append(monitor.read())
        recent = recent[-15:]
        if len(recent) == 15 and max(recent) - min(recent) < 3.0:
            break
        time.sleep(0.2)
    samples = []
    for _ in range(25):
        samples.append(monitor.read())
        time.sleep(0.04)
    return statistics.mean(samples)


def benchmark(item: dict[str, object], image: object, monitor: PowerMonitor,
              warmup: int, iterations: int) -> dict[str, object]:
    idle = cool_and_measure_idle(monitor)
    model = YOLO(str(item["checkpoint"]))
    model.model.float().to("cuda").eval()
    # model.float() above fixes FP32. Do not pass deprecated half=False because
    # this Ultralytics build logs a warning per call, contaminating latency.
    kwargs = dict(imgsz=640, device=0, batch=1, conf=0.25, iou=0.7,
                  max_det=300, verbose=False)
    with torch.inference_mode():
        for _ in range(warmup):
            model.predict(source=image, **kwargs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    monitor.start()
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iterations):
            model.predict(source=image, **kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    monitor.stop()
    watts = monitor.samples
    avg_power = statistics.mean(watts)
    peak_memory = torch.cuda.max_memory_allocated() / 2**20
    row = {
        "family": item["family"], "dataset": item["dataset"],
        "run": Path(item["run"]).relative_to(ROOT),
        "checkpoint": Path(item["checkpoint"]).relative_to(ROOT),
        "best_epoch": item["best_epoch"], "map50": item["map50"],
        "map50_95": item["map50_95"], "precision": "FP32", "imgsz": 640,
        "batch": 1, "warmup": warmup, "iterations": iterations,
        "latency_ms": elapsed * 1000 / iterations, "fps": iterations / elapsed,
        "idle_power_w": idle, "average_running_power_w": avg_power,
        "net_model_power_w": max(0.0, avg_power - idle),
        "peak_power_w": max(watts), "peak_allocated_vram_mib": peak_memory,
    }
    print(f"{item['dataset']}: {row['fps']:.2f} FPS, {avg_power:.2f} W, "
          f"mAP50={item['map50']:.4f}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iterations", type=int, default=500)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected = select_runs()
    image = validation_image()
    monitor = PowerMonitor()
    detail = OUTPUT / "full_tuned_family_benchmark_detail.csv"
    rows = []
    try:
        for item in selected:
            rows.append(benchmark(item, image, monitor, args.warmup, args.iterations))
            with detail.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
    finally:
        monitor.close()

    numeric = ["map50", "map50_95", "latency_ms", "fps", "idle_power_w",
               "average_running_power_w", "net_model_power_w", "peak_power_w",
               "peak_allocated_vram_mib"]
    summary_rows = []
    for family in dict.fromkeys(str(row["family"]) for row in rows):
        members = [row for row in rows if row["family"] == family]
        summary = {"family": family, "models": len(members)}
        for key in numeric:
            summary[f"mean_{key}"] = statistics.mean(float(row[key]) for row in members)
        summary_rows.append(summary)
    summary = OUTPUT / "full_tuned_family_comparison.csv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)
    print(f"Saved {detail}\nSaved {summary}")


if __name__ == "__main__":
    main()
