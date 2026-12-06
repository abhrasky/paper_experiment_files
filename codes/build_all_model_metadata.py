#!/usr/bin/env python3
"""Build model-level and family-level metadata for all full-tuned detectors."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "organized_tuned_models/comparison/full_tuned_family_benchmark_detail.csv"
ACCESSORIES_REPEAT = ROOT / "organized_tuned_models/comparison/accessories_power_remeasurement.csv"
OUT = ROOT / "organized_tuned_models/comparison/all_full_tuned_model_metadata"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(SOURCE)

    # Replace the known high-idle Accessories sample with the mean of its three
    # dedicated remeasurements. Accuracy and checkpoint identity stay unchanged.
    if ACCESSORIES_REPEAT.is_file():
        repeat = pd.read_csv(ACCESSORIES_REPEAT)
        accessories = repeat[repeat["dataset"] == "Accessories"]
        if not accessories.empty:
            index = frame.index[frame["dataset"] == "Accessories"][0]
            for column in [
                "latency_ms", "fps", "idle_power_w", "average_running_power_w",
                "net_model_power_w", "peak_power_w", "peak_allocated_vram_mib",
            ]:
                frame.loc[index, column] = accessories[column].mean()
            frame.loc[index, "runtime_measurement_source"] = (
                "mean of 3 Accessories dedicated remeasurements"
            )

    frame["runtime_measurement_source"] = frame["runtime_measurement_source"].fillna(
        "matched FP32 single-image benchmark; 30 warmups; 500 iterations"
    )

    metadata: list[dict[str, object]] = []
    for sequence, row in frame.iterrows():
        checkpoint = ROOT / str(row["checkpoint"])
        print(f"[{sequence + 1}/{len(frame)}] {row['dataset']}", flush=True)
        model = YOLO(str(checkpoint))
        names = [str(model.names[index]) for index in sorted(model.names)]
        metadata.append({
            "dataset": row["dataset"],
            "checkpoint_sha256": sha256(checkpoint),
            "checkpoint_size_bytes": checkpoint.stat().st_size,
            "checkpoint_size_mib": checkpoint.stat().st_size / 2**20,
            "parameters": sum(parameter.numel() for parameter in model.model.parameters()),
            "number_of_classes": len(names),
            "classes": "|".join(names),
        })
        del model

    enriched = frame.merge(pd.DataFrame(metadata), on="dataset", validate="one_to_one")
    enriched["gross_energy_j_per_image"] = (
        enriched["average_running_power_w"] / enriched["fps"]
    )
    enriched["net_energy_j_per_image"] = enriched["net_model_power_w"] / enriched["fps"]
    enriched["map50_per_fps"] = enriched["map50"] / enriched["fps"]
    enriched["map50_per_net_watt"] = enriched["map50"] / enriched["net_model_power_w"]
    enriched["map50_95_per_net_watt"] = (
        enriched["map50_95"] / enriched["net_model_power_w"]
    )
    enriched["map50_per_net_joule"] = (
        enriched["map50"] / enriched["net_energy_j_per_image"]
    )
    enriched["map50_per_vram_mib"] = (
        enriched["map50"] / enriched["peak_allocated_vram_mib"]
    )
    enriched.to_csv(OUT / "all_models_metadata.csv", index=False)

    numeric = [
        "map50", "map50_95", "parameters", "checkpoint_size_mib", "latency_ms",
        "fps", "idle_power_w", "average_running_power_w", "net_model_power_w",
        "peak_power_w", "peak_allocated_vram_mib", "gross_energy_j_per_image",
        "net_energy_j_per_image", "map50_per_fps", "map50_per_net_watt",
        "map50_95_per_net_watt", "map50_per_net_joule", "map50_per_vram_mib",
    ]
    family = enriched.groupby("family", sort=False)[numeric].mean().reset_index()
    family.insert(1, "models", enriched.groupby("family", sort=False).size().values)
    family["accuracy_aggregation"] = "macro-mean of each member model's validation mAP"
    family["runtime_aggregation"] = "macro-mean of member model runtime measurements"
    family.to_csv(OUT / "family_macro_averages.csv", index=False)
    print(f"Saved {OUT / 'all_models_metadata.csv'}")
    print(f"Saved {OUT / 'family_macro_averages.csv'}")


if __name__ == "__main__":
    main()
