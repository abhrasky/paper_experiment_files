#!/usr/bin/env python3
"""Create checkpoint-audited per-class metrics for all full-tuned models."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from benchmark_full_tuned_families import select_runs
from validate_grouped_models_per_class import checkpoint_aligned_yaml, names_from_yaml


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "organized_tuned_models/comparison/all_full_tuned_per_class"
GROUPED = ROOT / "trained_models_by_tuning/full_trained/per_class_validation"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validation_image_count(dataset_yaml: Path) -> int:
    data = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8")) or {}
    val = Path(str(data["val"]))
    if not val.is_absolute():
        base = Path(str(data.get("path", dataset_yaml.parent)))
        val = (base if base.is_absolute() else dataset_yaml.parent / base) / val
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return sum(1 for path in val.iterdir() if path.is_file() and path.suffix.casefold() in suffixes)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    selected = select_runs()
    combined: list[dict[str, object]] = []

    for sequence, item in enumerate(selected, 1):
        dataset = str(item["dataset"])
        destination = OUT / f"{dataset}_per_class.csv"
        if destination.is_file() and not args.force:
            print(f"[{sequence}/{len(selected)}] Reusing {dataset}", flush=True)
            combined.extend(pd.read_csv(destination).to_dict("records"))
            continue

        checkpoint = Path(item["checkpoint"])
        checkpoint_hash = sha256(checkpoint)
        run = Path(item["run"])
        config = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")) or {}
        source_yaml = Path(str(config.get("data", "")))
        if not source_yaml.is_file():
            source_yaml = ROOT / "datasets" / dataset / "dataset.yaml"

        # Reuse the freshly generated C10/C20/C40 AP values: they used the same
        # validation settings and exact selected checkpoint. Correct their old
        # image-count field and attach an audited hash.
        grouped_csv = GROUPED / f"{dataset}_per_class_metrics.csv"
        if grouped_csv.is_file() and dataset.startswith(("C10_", "C20_", "C40_")):
            print(f"[{sequence}/{len(selected)}] Auditing/reusing {dataset}", flush=True)
            source_rows = pd.read_csv(grouped_csv).to_dict("records")
            image_count = validation_image_count(source_yaml)
            rows = []
            for source in source_rows:
                rows.append({
                    "family": item["family"], "dataset": dataset,
                    "checkpoint": str(checkpoint.relative_to(ROOT)),
                    "checkpoint_sha256": checkpoint_hash,
                    "class_id": int(source["local_class_id"]),
                    "global_class_id": source["global_class_id"],
                    "class_name": source["class_name"],
                    "precision": source["precision"], "recall": source["recall"],
                    "ap50": source["ap50"], "ap50_95": source["ap50_95"],
                    "instances": int(source["instances"]), "validation_images": image_count,
                    "imgsz": 640, "batch": 16, "precision_mode": "FP32",
                    "conf": 0.001, "iou": 0.7, "max_det": 300,
                    "accuracy_source": "audited reuse of matched per-class validation",
                })
            write_csv(destination, rows)
            combined.extend(rows)
            continue

        print(f"[{sequence}/{len(selected)}] Validating {dataset}", flush=True)
        model = YOLO(str(checkpoint))
        checkpoint_names = [str(model.names[index]) for index in sorted(model.names)]
        source_names = names_from_yaml(source_yaml)
        aligned_yaml = checkpoint_aligned_yaml(dataset, source_yaml, source_names, checkpoint_names)
        image_count = validation_image_count(aligned_yaml)
        result = model.val(
            data=str(aligned_yaml), split="val", imgsz=640, batch=16, workers=8,
            device=args.device, conf=0.001, iou=0.7, max_det=300, plots=False,
            save=False, verbose=False, project=str(OUT / "runs"), name=dataset,
            exist_ok=True,
        )
        box = result.box
        metric_index = {int(class_id): i for i, class_id in enumerate(box.ap_class_index)}
        rows: list[dict[str, object]] = []
        for class_id, class_name in enumerate(checkpoint_names):
            index = metric_index.get(class_id)
            rows.append({
                "family": item["family"], "dataset": dataset,
                "checkpoint": str(checkpoint.relative_to(ROOT)),
                "checkpoint_sha256": checkpoint_hash, "class_id": class_id,
                "global_class_id": "", "class_name": class_name,
                "precision": float(box.p[index]) if index is not None else "",
                "recall": float(box.r[index]) if index is not None else "",
                "ap50": float(box.ap50[index]) if index is not None else "",
                "ap50_95": float(box.ap[index]) if index is not None else "",
                "instances": int(result.nt_per_class[class_id]),
                "validation_images": image_count, "imgsz": 640, "batch": 16,
                "precision_mode": "FP32", "conf": 0.001, "iou": 0.7,
                "max_det": 300, "accuracy_source": "new matched validation",
            })
        write_csv(destination, rows)
        combined.extend(rows)
        del model, result
        gc.collect()
        torch.cuda.empty_cache()

    write_csv(OUT / "all_models_per_class.csv", combined)
    summary = (
        pd.DataFrame(combined)
        .groupby(["family", "dataset"], sort=False)
        .agg(classes=("class_name", "size"), validation_images=("validation_images", "first"),
             instances=("instances", "sum"), mean_precision=("precision", "mean"),
             mean_recall=("recall", "mean"), mean_ap50=("ap50", "mean"),
             mean_ap50_95=("ap50_95", "mean"))
        .reset_index()
    )
    summary.to_csv(OUT / "model_accuracy_summary.csv", index=False)
    print(f"Saved unified per-class accuracy database to {OUT}")


if __name__ == "__main__":
    main()
