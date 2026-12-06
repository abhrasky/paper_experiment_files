#!/usr/bin/env python3
"""Merge audited accuracy and five-repeat resources into the ICAS model database."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
ACCURACY = ROOT / "organized_tuned_models/comparison/all_full_tuned_per_class"
RUNTIME = ROOT / "organized_tuned_models/comparison/all_models_reproducible_benchmark"
LEGACY = ROOT / "organized_tuned_models/comparison/all_full_tuned_model_metadata/all_models_metadata.csv"
OUT = ROOT / "organized_tuned_models/comparison/icas_model_database"


def runtime_name(dataset: str) -> str:
    return "YOLO11s_80class" if dataset == "All" else dataset


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_class = pd.read_csv(ACCURACY / "all_models_per_class.csv")
    accuracy = pd.read_csv(ACCURACY / "model_accuracy_summary.csv")
    runtime = pd.read_csv(RUNTIME / "runtime_summary.csv")
    architecture = pd.read_csv(RUNTIME / "model_architecture_metadata.csv")
    legacy = pd.read_csv(LEGACY)

    accuracy["model"] = accuracy.dataset.map(runtime_name)
    per_class["model"] = per_class.dataset.map(runtime_name)
    legacy["model"] = legacy.dataset.map(runtime_name)

    # Runtime summary already contains architecture fields, but merge only the
    # resource columns so identity remains sourced once and is easy to audit.
    resource_columns = [
        "model", "completed_repeats", "requested_repeats",
        "latency_ms_mean", "latency_ms_sd", "fps_mean", "fps_sd",
        "idle_power_w_mean", "idle_power_w_sd", "running_power_w_mean",
        "running_power_w_sd", "net_power_w_mean", "net_power_w_sd",
        "peak_power_w_mean", "peak_power_w_sd",
        "gross_energy_j_per_image_mean", "gross_energy_j_per_image_sd",
        "net_energy_j_per_image_mean", "net_energy_j_per_image_sd",
        "peak_allocated_vram_mib_mean", "peak_allocated_vram_mib_sd",
        "peak_reserved_vram_mib_mean", "peak_reserved_vram_mib_sd",
        "peak_device_used_vram_mib_mean", "peak_device_used_vram_mib_sd",
    ]
    identity_columns = [
        "model", "family", "checkpoint", "checkpoint_sha256",
        "checkpoint_size_bytes", "checkpoint_size_mib", "parameters",
        "number_of_classes", "classes",
    ]
    model_db = (
        accuracy.merge(architecture[identity_columns], on=["model", "family"], validate="one_to_one")
        .merge(runtime[resource_columns], on="model", validate="one_to_one")
    )
    training_metrics = legacy[["model", "map50", "map50_95", "best_epoch"]].rename(columns={
        "map50": "training_record_best_map50",
        "map50_95": "training_record_best_map50_95",
        "best_epoch": "training_record_best_epoch",
    })
    model_db = model_db.merge(training_metrics, on="model", validate="one_to_one")
    model_db["map50_per_fps"] = model_db.mean_ap50 / model_db.fps_mean
    model_db["map50_per_running_watt"] = model_db.mean_ap50 / model_db.running_power_w_mean
    model_db["map50_per_net_watt"] = model_db.mean_ap50 / model_db.net_power_w_mean
    model_db["map50_per_gross_joule"] = (
        model_db.mean_ap50 / model_db.gross_energy_j_per_image_mean
    )
    model_db["map50_per_net_joule"] = model_db.mean_ap50 / model_db.net_energy_j_per_image_mean
    model_db["map50_per_allocated_vram_mib"] = (
        model_db.mean_ap50 / model_db.peak_allocated_vram_mib_mean
    )
    model_db.to_csv(OUT / "model_database.csv", index=False)

    attach = model_db.drop(columns=[
        "family", "dataset", "classes", "validation_images", "instances",
        "mean_precision", "mean_recall", "mean_ap50", "mean_ap50_95",
    ], errors="ignore")
    class_db = per_class.merge(attach, on="model", validate="many_to_one")
    class_db.to_csv(OUT / "per_class_model_database.csv", index=False)

    numeric = [
        "mean_precision", "mean_recall", "mean_ap50", "mean_ap50_95", "parameters",
        "checkpoint_size_mib", "latency_ms_mean", "fps_mean", "running_power_w_mean",
        "net_power_w_mean", "gross_energy_j_per_image_mean", "net_energy_j_per_image_mean",
        "peak_allocated_vram_mib_mean", "peak_reserved_vram_mib_mean",
        "map50_per_fps", "map50_per_running_watt", "map50_per_net_watt",
        "map50_per_gross_joule", "map50_per_net_joule",
        "map50_per_allocated_vram_mib",
    ]
    family_db = model_db.groupby("family", sort=False)[numeric].mean().reset_index()
    counts = model_db.groupby("family", sort=False).size().rename("models").reset_index()
    family_db = counts.merge(family_db, on="family", validate="one_to_one")
    family_db["accuracy_aggregation"] = "macro-mean of member-model per-class means"
    family_db["resource_aggregation"] = "macro-mean of member-model 5-repeat means"
    family_db.to_csv(OUT / "family_database.csv", index=False)

    # Fail loudly if the database is incomplete or identities disagree.
    assert len(model_db) == 27
    assert len(class_db) == int(model_db.number_of_classes.sum())
    assert (model_db.completed_repeats == 5).all()
    assert (model_db.requested_repeats == 5).all()
    hash_check = per_class.groupby("model").checkpoint_sha256.first()
    expected_hash = model_db.set_index("model").checkpoint_sha256
    assert hash_check.sort_index().equals(expected_hash.sort_index())
    print(f"Models: {len(model_db)}")
    print(f"Model-class rows: {len(class_db)}")
    print(f"Runtime repetitions: {int(model_db.completed_repeats.sum())}")
    print(f"Saved final ICAS database to {OUT}")


if __name__ == "__main__":
    main()
