#!/usr/bin/env python3
"""Validate canonical C10/C20/C40 checkpoints and export per-class metrics."""

from __future__ import annotations

import argparse
import csv
import gc
import os
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from benchmark_full_tuned_families import select_runs


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "trained_models_by_tuning/full_trained/per_class_validation"


def names_from_yaml(path: Path) -> list[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    names = data.get("names", [])
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda value: int(value))]
    return [str(name) for name in names]


def global_name_map() -> dict[str, int]:
    # This YAML contains all 80 classes; map by name so subset-local IDs do not
    # leak into the ICAS model database.
    names = names_from_yaml(ROOT / "datasets/All/dataset.yaml")
    return {name.casefold(): index for index, name in enumerate(names)}


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_aligned_yaml(
    dataset_name: str,
    source_yaml: Path,
    source_names: list[str],
    checkpoint_names: list[str],
) -> Path:
    """Create a validation view whose label IDs follow checkpoint class order."""
    if source_names == checkpoint_names:
        return source_yaml

    source = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    image_dir = Path(str(source["val"]))
    if not image_dir.is_absolute():
        image_dir = Path(str(source.get("path", source_yaml.parent))) / image_dir
    label_dir = Path(str(image_dir).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"))

    staging = OUTPUT / "aligned_datasets" / dataset_name
    staged_images = staging / "images" / "val"
    staged_labels = staging / "labels" / "val"
    staged_images.mkdir(parents=True, exist_ok=True)
    staged_labels.mkdir(parents=True, exist_ok=True)

    target_by_name = {name.casefold(): index for index, name in enumerate(checkpoint_names)}
    remap = {
        old_id: target_by_name[name.casefold()]
        for old_id, name in enumerate(source_names)
    }
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    for image_path in image_dir.iterdir():
        if not image_path.is_file() or image_path.suffix.casefold() not in image_suffixes:
            continue
        image_link = staged_images / image_path.name
        if not image_link.exists():
            image_link.symlink_to(image_path)
        source_label = label_dir / f"{image_path.stem}.txt"
        target_label = staged_labels / f"{image_path.stem}.txt"
        lines: list[str] = []
        if source_label.is_file():
            for line in source_label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if fields:
                    fields[0] = str(remap[int(fields[0])])
                    lines.append(" ".join(fields))
        target_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    aligned_yaml = staging / "dataset.yaml"
    aligned = {
        "path": str(staging),
        "train": str(staged_images),
        "val": str(staged_images),
        "nc": len(checkpoint_names),
        "names": {index: name for index, name in enumerate(checkpoint_names)},
    }
    aligned_yaml.write_text(yaml.safe_dump(aligned, sort_keys=False), encoding="utf-8")
    return aligned_yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    global_ids = global_name_map()
    selected = [
        item for item in select_runs()
        if str(item["dataset"]).startswith(("C10_", "C20_", "C40_"))
    ]
    combined: list[dict[str, object]] = []

    for sequence, item in enumerate(selected, 1):
        dataset_name = str(item["dataset"])
        output_csv = OUTPUT / f"{dataset_name}_per_class_metrics.csv"
        if output_csv.is_file() and not args.force:
            print(f"[{sequence}/{len(selected)}] Reusing {output_csv.name}", flush=True)
            combined.extend(pd.read_csv(output_csv).to_dict("records"))
            continue

        run = Path(item["run"])
        config = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")) or {}
        dataset_yaml = Path(str(config["data"]))
        if not dataset_yaml.is_file():
            dataset_yaml = ROOT / "datasets" / dataset_name / "dataset.yaml"
        source_names = names_from_yaml(dataset_yaml)

        print(
            f"[{sequence}/{len(selected)}] Validating {dataset_name}: "
            f"{item['checkpoint']}", flush=True,
        )
        model = YOLO(str(item["checkpoint"]))
        local_names = [str(model.names[index]) for index in sorted(model.names)]
        dataset_yaml = checkpoint_aligned_yaml(
            dataset_name, dataset_yaml, source_names, local_names,
        )
        result = model.val(
            data=str(dataset_yaml), split="val", imgsz=args.imgsz,
            batch=args.batch, workers=args.workers, device=args.device,
            conf=0.001, iou=0.7, max_det=300, half=False,
            plots=False, save=False, verbose=False,
            project=str(OUTPUT / "runs"), name=dataset_name, exist_ok=True,
        )

        box = result.box
        class_indices = [int(value) for value in box.ap_class_index]
        index_to_metric = {class_id: index for index, class_id in enumerate(class_indices)}
        rows: list[dict[str, object]] = []
        for local_id, class_name in enumerate(local_names):
            metric_index = index_to_metric.get(local_id)
            row = {
                "family": str(item["family"]),
                "dataset": dataset_name,
                "run_name": run.name,
                "checkpoint": str(Path(item["checkpoint"]).relative_to(ROOT)),
                "dataset_yaml": str(dataset_yaml),
                "local_class_id": local_id,
                "global_class_id": global_ids.get(class_name.casefold(), ""),
                "class_name": class_name,
                "precision": float(box.p[metric_index]) if metric_index is not None else "",
                "recall": float(box.r[metric_index]) if metric_index is not None else "",
                "ap50": float(box.ap50[metric_index]) if metric_index is not None else "",
                "ap50_95": float(box.ap[metric_index]) if metric_index is not None else "",
                # Ultralytics 8.4 removed DetMetrics.seen. Count the validation
                # image paths; result.nt_per_image is class-sized in this API.
                "images": sum(
                    1 for path in Path(str((yaml.safe_load(dataset_yaml.read_text()) or {})["val"])).iterdir()
                    if path.is_file()
                ),
                "instances": int(result.nt_per_class[local_id]) if local_id < len(result.nt_per_class) else 0,
                "imgsz": args.imgsz,
                "batch": args.batch,
                "conf": 0.001,
                "iou": 0.7,
            }
            rows.append(row)
        write_rows(output_csv, rows)
        combined.extend(rows)
        print(f"Saved {output_csv}", flush=True)
        del model, result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    combined_path = OUTPUT / "grouped_models_per_class_metrics.csv"
    write_rows(combined_path, combined)
    print(f"Saved combined metrics: {combined_path}")


if __name__ == "__main__":
    main()
