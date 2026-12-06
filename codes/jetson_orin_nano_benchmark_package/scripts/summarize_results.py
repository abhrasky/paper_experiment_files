#!/usr/bin/env python3
"""Create per-model and per-family summaries from runtime_raw.csv."""

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/runtime_raw.csv")
    args = parser.parse_args()
    source = Path(args.input)
    frame = pd.read_csv(source)
    metrics = [
        "latency_ms", "fps", "idle_power_w", "running_power_w", "net_power_w",
        "gross_energy_j_per_image", "process_rss_peak_mib",
        "process_rss_delta_mib", "cuda_peak_allocated_mib",
        "temperature_before_c", "temperature_after_c",
    ]
    available = [name for name in metrics if name in frame and frame[name].notna().any()]
    model = frame.groupby(["family", "model"], sort=False)[available].agg(["mean", "std", "median"])
    model.columns = [f"{metric}_{stat}" for metric, stat in model.columns]
    model = model.reset_index()
    family = model.groupby("family", sort=False).mean(numeric_only=True).reset_index()
    model.to_csv(source.parent / "runtime_model_summary.csv", index=False)
    family.to_csv(source.parent / "runtime_family_summary.csv", index=False)
    print(model.to_string(index=False))


if __name__ == "__main__":
    main()
