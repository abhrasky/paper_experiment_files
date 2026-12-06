#!/usr/bin/env python3
"""Reproducible single-image FP32 benchmark for ICAS candidate detectors."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import platform
import statistics
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pynvml
import torch
import ultralytics
import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "organized_tuned_models/comparison/reproducible_candidate_benchmark"
MODELS = {
    "C20_1_YOLO11n": ROOT / "runs/detect/Old/C20_1_backbone_frozen_v11n/weights/best.pt",
    "C40_1_YOLO11n": ROOT / "runs/detect/Old/C40_1_backbone_frozen_v11n/weights/best.pt",
    "YOLO11s_80class": ROOT / "runs/detect/Old/All_backbone_frozen_v11s/weights/best.pt",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validation_image() -> tuple[Path, np.ndarray]:
    data = yaml.safe_load((ROOT / "datasets/All/dataset.yaml").read_text())
    val = Path(str(data["val"]))
    if not val.is_absolute():
        base = Path(str(data.get("path", ROOT / "datasets/All")))
        val = (base if base.is_absolute() else ROOT / base) / val
    candidates = sorted(
        path for suffix in ("*.jpg", "*.jpeg", "*.png") for path in val.rglob(suffix)
    )
    for path in candidates:
        image = cv2.imread(str(path))
        if image is not None:
            return path, image
    raise FileNotFoundError(f"No readable validation image under {val}")


class NvmlMonitor:
    def __init__(self, interval_s: float = 0.02):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval_s = interval_s
        self.samples: list[float] = []
        self.memory_samples: list[float] = []
        self.active = False
        self.thread: threading.Thread | None = None

    def power(self) -> float:
        return pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0

    def used_mib(self) -> float:
        return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20

    def temperature_c(self) -> int:
        return int(pynvml.nvmlDeviceGetTemperature(
            self.handle, pynvml.NVML_TEMPERATURE_GPU
        ))

    def graphics_clock_mhz(self) -> int:
        return int(pynvml.nvmlDeviceGetClockInfo(
            self.handle, pynvml.NVML_CLOCK_GRAPHICS
        ))

    def start(self) -> None:
        self.samples = []
        self.memory_samples = []
        self.active = True
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def _sample(self) -> None:
        while self.active:
            self.samples.append(self.power())
            self.memory_samples.append(self.used_mib())
            time.sleep(self.interval_s)

    def stop(self) -> None:
        self.active = False
        if self.thread:
            self.thread.join()

    def close(self) -> None:
        pynvml.nvmlShutdown()


def stable_idle(monitor: NvmlMonitor, timeout_s: float = 45.0) -> tuple[float, float]:
    deadline = time.monotonic() + timeout_s
    recent: list[float] = []
    while time.monotonic() < deadline:
        recent.append(monitor.power())
        recent = recent[-20:]
        if len(recent) == 20 and max(recent) - min(recent) <= 2.0:
            break
        time.sleep(0.2)
    samples = []
    for _ in range(50):
        samples.append(monitor.power())
        time.sleep(0.04)
    return statistics.mean(samples), statistics.pstdev(samples)


def wait_for_cooldown(
    monitor: NvmlMonitor,
    baseline_power_w: float,
    min_rest_s: float = 10.0,
    tolerance_w: float = 3.0,
    consecutive_samples: int = 10,
    timeout_s: float = 120.0,
) -> dict[str, object]:
    """Rest, then require sustained power close to the unloaded GPU baseline."""
    started = time.monotonic()
    time.sleep(min_rest_s)
    threshold = baseline_power_w + tolerance_w
    accepted: list[float] = []
    timed_out = False
    while True:
        power_w = monitor.power()
        accepted = accepted + [power_w] if power_w <= threshold else []
        if len(accepted) >= consecutive_samples:
            break
        if time.monotonic() - started >= timeout_s:
            timed_out = True
            break
        time.sleep(0.5)
    return {
        "cooldown_s": time.monotonic() - started,
        "cooldown_target_power_w": threshold,
        "cooldown_final_power_w": monitor.power(),
        "cooldown_final_temperature_c": monitor.temperature_c(),
        "cooldown_final_graphics_clock_mhz": monitor.graphics_clock_mhz(),
        "cooldown_timed_out": timed_out,
    }


def model_metadata(name: str, checkpoint: Path) -> dict[str, object]:
    model = YOLO(str(checkpoint))
    parameters = sum(parameter.numel() for parameter in model.model.parameters())
    trainable = sum(parameter.numel() for parameter in model.model.parameters() if parameter.requires_grad)
    names = [str(model.names[index]) for index in sorted(model.names)]
    row = {
        "model": name,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_size_mib": checkpoint.stat().st_size / 2**20,
        "parameters": parameters,
        "trainable_parameters_loaded": trainable,
        "number_of_classes": len(names),
        "classes": "|".join(names),
    }
    del model
    gc.collect()
    return row


def run_once(
    name: str,
    checkpoint: Path,
    image: np.ndarray,
    monitor: NvmlMonitor,
    repeat: int,
    warmup: int,
    iterations: int,
    pre_run: dict[str, object] | None = None,
) -> dict[str, object]:
    model = YOLO(str(checkpoint))
    model.model.float().to("cuda").eval()
    kwargs = dict(imgsz=640, device=0, batch=1, conf=0.25, iou=0.7,
                  max_det=300, verbose=False)
    with torch.inference_mode():
        for _ in range(warmup):
            model.predict(source=image, **kwargs)
    torch.cuda.synchronize()
    idle_w, idle_sd = stable_idle(monitor)
    with torch.inference_mode():
        for _ in range(10):
            model.predict(source=image, **kwargs)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline_allocated = torch.cuda.memory_allocated()
    baseline_reserved = torch.cuda.memory_reserved()
    baseline_nvml = monitor.used_mib()
    monitor.start()
    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iterations):
            model.predict(source=image, **kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    monitor.stop()
    power = monitor.samples
    running_w = statistics.mean(power)
    net_w = max(0.0, running_w - idle_w)
    row = {
        "model": name,
        "repeat": repeat,
        "precision": "FP32",
        "mode": "eval+torch.inference_mode",
        "api": "ultralytics.YOLO.predict",
        "input_batch": 1,
        "imgsz": 640,
        "conf": 0.25,
        "iou": 0.7,
        "max_det": 300,
        "warmup_iterations": warmup + 10,
        "timed_iterations": iterations,
        "latency_ms": elapsed * 1000 / iterations,
        "fps": iterations / elapsed,
        "idle_power_w": idle_w,
        "idle_power_sd_w": idle_sd,
        "running_power_w": running_w,
        "net_power_w": net_w,
        "peak_power_w": max(power),
        "gross_energy_j_per_image": running_w * elapsed / iterations,
        "net_energy_j_per_image": net_w * elapsed / iterations,
        "baseline_allocated_vram_mib": baseline_allocated / 2**20,
        "peak_allocated_vram_mib": torch.cuda.max_memory_allocated() / 2**20,
        "baseline_reserved_vram_mib": baseline_reserved / 2**20,
        "peak_reserved_vram_mib": torch.cuda.max_memory_reserved() / 2**20,
        "baseline_device_used_vram_mib": baseline_nvml,
        "peak_device_used_vram_mib": max(monitor.memory_samples),
        "power_samples": len(power),
    }
    if pre_run:
        row.update(pre_run)
    print(f"repeat={repeat} {name}: {row['fps']:.2f} FPS, "
          f"net={net_w:.2f} W, alloc={row['peak_allocated_vram_mib']:.2f} MiB", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return row


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=1000)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    image_path, image = validation_image()
    metadata = [model_metadata(name, path) for name, path in MODELS.items()]
    monitor = NvmlMonitor()
    driver_version = pynvml.nvmlSystemGetDriverVersion()
    raw: list[dict[str, object]] = []
    names = list(MODELS)
    try:
        for repeat in range(1, args.repeats + 1):
            # Rotate order to reduce systematic clock/thermal bias.
            order = names[(repeat - 1) % len(names):] + names[:(repeat - 1) % len(names)]
            for name in order:
                raw.append(run_once(name, MODELS[name], image, monitor, repeat,
                                    args.warmup, args.iterations))
    finally:
        monitor.close()
    write_csv(OUT / "runtime_raw_repeats.csv", raw)

    summary: list[dict[str, object]] = []
    numeric = ["latency_ms", "fps", "idle_power_w", "running_power_w", "net_power_w",
               "peak_power_w", "gross_energy_j_per_image", "net_energy_j_per_image",
               "peak_allocated_vram_mib", "peak_reserved_vram_mib",
               "peak_device_used_vram_mib"]
    meta_by_name = {str(row["model"]): row for row in metadata}
    for name in names:
        members = [row for row in raw if row["model"] == name]
        row = dict(meta_by_name[name])
        row["repeats"] = len(members)
        for key in numeric:
            values = [float(member[key]) for member in members]
            row[f"{key}_mean"] = statistics.mean(values)
            row[f"{key}_sd"] = statistics.stdev(values) if len(values) > 1 else 0.0
            row[f"{key}_median"] = statistics.median(values)
        summary.append(row)
    write_csv(OUT / "runtime_summary.csv", summary)

    environment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "pytorch_cuda": torch.version.cuda,
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "driver": driver_version,
        "image_path": str(image_path),
        "image_sha256": sha256(image_path),
        "image_shape_hwc": list(image.shape),
        "protocol": vars(args),
        "order_policy": "cyclic rotation per repeat",
        "power_sample_interval_s": 0.02,
    }
    (OUT / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    print(f"Saved reproducible benchmark to {OUT}")


if __name__ == "__main__":
    main()
