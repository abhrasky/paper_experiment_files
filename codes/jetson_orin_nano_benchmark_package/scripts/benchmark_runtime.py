#!/usr/bin/env python3
"""Portable FP32 FPS, power, energy, and memory benchmark for ICAS models."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import re
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import ultralytics
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


class Sampler:
    """Samples total-device input power and process RSS in a background thread."""

    name = "none"

    def __init__(self, interval_s: float):
        self.interval_s = interval_s
        self.power_w: list[float] = []
        self.rss_mib: list[float] = []
        self._active = False
        self._thread: threading.Thread | None = None
        self._process = psutil.Process(os.getpid())

    def read_power_w(self) -> float | None:
        return None

    def start(self) -> None:
        self.power_w = []
        self.rss_mib = []
        self._active = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._active:
            value = self.read_power_w()
            if value is not None:
                self.power_w.append(value)
            self.rss_mib.append(self._process.memory_info().rss / 2**20)
            time.sleep(self.interval_s)

    def stop(self) -> None:
        self._active = False
        if self._thread:
            self._thread.join()

    def close(self) -> None:
        pass


class TegrastatsSampler(Sampler):
    name = "tegrastats_total_board_vdd_in"
    pattern = re.compile(r"(?:VDD_IN|POM_5V_IN)\s+(\d+)mW(?:/(\d+)mW)?")

    def __init__(self, interval_s: float):
        super().__init__(interval_s)
        self.latest_w: float | None = None
        self.proc: subprocess.Popen | None = None
        self.reader: threading.Thread | None = None

    def start(self) -> None:
        interval_ms = max(20, round(self.interval_s * 1000))
        self.proc = subprocess.Popen(
            ["tegrastats", "--interval", str(interval_ms)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )

        def read_lines() -> None:
            assert self.proc and self.proc.stdout
            for line in self.proc.stdout:
                match = self.pattern.search(line)
                if match:
                    self.latest_w = float(match.group(1)) / 1000.0

        self.reader = threading.Thread(target=read_lines, daemon=True)
        self.reader.start()
        super().start()

    def read_power_w(self) -> float | None:
        return self.latest_w

    def stop(self) -> None:
        super().stop()
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.reader:
            self.reader.join(timeout=3)


class INA219Sampler(Sampler):
    name = "ina219_external_board_input"

    def __init__(self, interval_s: float, address: int):
        super().__init__(interval_s)
        import board
        import busio
        from adafruit_ina219 import INA219

        self.i2c = busio.I2C(board.SCL, board.SDA)
        self.sensor = INA219(self.i2c, addr=address)

    def read_power_w(self) -> float | None:
        return float(self.sensor.power) / 1000.0

    def close(self) -> None:
        self.i2c.deinit()


def make_sampler(kind: str, interval_s: float, ina_address: int) -> Sampler:
    if kind == "auto":
        kind = "tegrastats" if Path("/usr/bin/tegrastats").exists() else "none"
    if kind == "tegrastats":
        return TegrastatsSampler(interval_s)
    if kind == "ina219":
        return INA219Sampler(interval_s, ina_address)
    return Sampler(interval_s)


def thermal_c() -> float | None:
    values = []
    for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            value = float(path.read_text().strip())
            values.append(value / 1000.0 if value > 1000 else value)
        except (OSError, ValueError):
            pass
    return max(values) if values else None


def synchronize(device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def detect_device(requested: str) -> str:
    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    return requested


def idle_power(sampler: Sampler, seconds: float) -> float | None:
    if sampler.name == "none":
        return None
    sampler.start()
    time.sleep(seconds)
    sampler.stop()
    return mean(sampler.power_w)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "config/models_manifest.csv"))
    parser.add_argument("--source", default=str(ROOT / "assets/benchmark_image.jpg"))
    parser.add_argument("--output", default=str(ROOT / "results/runtime_raw.csv"))
    parser.add_argument("--device", default="auto", help="auto, cpu, or CUDA index such as 0")
    parser.add_argument("--power-backend", choices=["auto", "tegrastats", "ina219", "none"], default="auto")
    parser.add_argument("--ina-address", type=lambda x: int(x, 0), default=0x40)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cooldown-seconds", type=float, default=30.0)
    parser.add_argument("--idle-sample-seconds", type=float, default=5.0)
    parser.add_argument("--sample-interval", type=float, default=0.1)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--models", nargs="*", help="Optional model names from the manifest")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    if args.models:
        wanted = set(args.models)
        manifest = [row for row in manifest if row["model"] in wanted]
        missing = wanted - {row["model"] for row in manifest}
        if missing:
            raise ValueError(f"Unknown model names: {sorted(missing)}")
    if not manifest:
        raise RuntimeError("No models selected")

    source = Path(args.source).resolve()
    image = cv2.imread(str(source))
    if image is None:
        raise FileNotFoundError(source)
    device = detect_device(args.device)
    output = Path(args.output).resolve()
    rows: list[dict] = []
    if args.resume and output.is_file():
        with output.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    completed = {(row["model"], int(row["repeat"])) for row in rows}
    sampler = make_sampler(args.power_backend, args.sample_interval, args.ina_address)

    environment = {
        "created_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
        "cuda": torch.version.cuda, "device": device,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "power_backend": sampler.name, "source": str(source),
        "source_sha256": sha256(source), "protocol": vars(args),
        "power_scope": "whole-board input" if sampler.name != "none" else "not measured",
        "torch_cpu_threads": torch.get_num_threads(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    (output.parent / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")

    try:
        names = [row["model"] for row in manifest]
        for repeat in range(1, args.repeats + 1):
            shift = (repeat - 1) % len(names)
            ordered_names = names[shift:] + names[:shift]
            by_name = {row["model"]: row for row in manifest}
            for position, name in enumerate(ordered_names, 1):
                if (name, repeat) in completed:
                    print(f"Reusing {name} repeat {repeat}", flush=True)
                    continue
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                time.sleep(args.cooldown_seconds)
                temp_before = thermal_c()
                idle_w = idle_power(sampler, args.idle_sample_seconds)
                item = by_name[name]
                checkpoint = ROOT / item["relative_path"]
                actual_hash = sha256(checkpoint)
                if actual_hash != item["sha256"]:
                    raise RuntimeError(f"Hash mismatch for {checkpoint}")

                print(f"[{repeat}/{args.repeats} {position}/{len(names)}] {name}", flush=True)
                model = YOLO(str(checkpoint))
                model.model.float().eval()
                kwargs = dict(
                    imgsz=args.imgsz, device=device, batch=1, half=False,
                    conf=0.25, iou=0.7, max_det=300, verbose=False,
                )
                with torch.inference_mode():
                    for _ in range(args.warmup):
                        model.predict(source=image, **kwargs)
                synchronize(device)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                baseline_rss = psutil.Process(os.getpid()).memory_info().rss / 2**20
                sampler.start()
                started = time.perf_counter()
                with torch.inference_mode():
                    for _ in range(args.iterations):
                        model.predict(source=image, **kwargs)
                synchronize(device)
                elapsed = time.perf_counter() - started
                sampler.stop()
                running_w = mean(sampler.power_w)
                fps = args.iterations / elapsed
                peak_rss = max(sampler.rss_mib) if sampler.rss_mib else baseline_rss
                row = {
                    "model": name, "family": item["family"], "repeat": repeat,
                    "checkpoint_sha256": actual_hash, "device": device,
                    "precision": "FP32", "api": "ultralytics.YOLO.predict",
                    "batch": 1, "imgsz": args.imgsz,
                    "warmup_iterations": args.warmup,
                    "timed_iterations": args.iterations,
                    "latency_ms": elapsed * 1000 / args.iterations, "fps": fps,
                    "power_backend": sampler.name, "power_scope": environment["power_scope"],
                    "idle_power_w": idle_w, "running_power_w": running_w,
                    "net_power_w": (running_w - idle_w) if running_w is not None and idle_w is not None else None,
                    "gross_energy_j_per_image": running_w / fps if running_w is not None else None,
                    "process_rss_baseline_mib": baseline_rss,
                    "process_rss_peak_mib": peak_rss,
                    "process_rss_delta_mib": peak_rss - baseline_rss,
                    "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
                    "temperature_before_c": temp_before,
                    "temperature_after_c": thermal_c(),
                    "power_samples": len(sampler.power_w),
                    "cooldown_seconds": args.cooldown_seconds,
                }
                rows.append(row)
                write_csv(output, rows)
                power_text = f", {running_w:.2f} W" if running_w is not None else ", power N/A"
                print(f"  {fps:.2f} FPS{power_text}, peak RSS {peak_rss:.1f} MiB", flush=True)
                del model
    finally:
        sampler.close()

    print(f"Saved {len(rows)} runs to {output}")


if __name__ == "__main__":
    main()
