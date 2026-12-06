#!/usr/bin/env python3
"""Semantic 10C5 ICAS test: 3 mandatory and 2 optional classes."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


ROOT = Path(__file__).resolve().parent
DB = ROOT / "organized_tuned_models/comparison/icas_model_database"
OUT = DB / "semantic_10c5_ilp_tests"


def benefit(values: pd.Series) -> pd.Series:
    span = values.max() - values.min()
    return pd.Series(1.0, index=values.index) if span == 0 else (values - values.min()) / span


def cost(values: pd.Series) -> pd.Series:
    span = values.max() - values.min()
    return pd.Series(1.0, index=values.index) if span == 0 else (values.max() - values) / span


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20260920)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--mandatory-count", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.mandatory_count <= 5:
        raise ValueError("--mandatory-count must be between 1 and 5")
    output = OUT / f"mandatory_{args.mandatory_count}_of_5"
    output.mkdir(parents=True, exist_ok=True)
    model_db = pd.read_csv(DB / "model_database.csv")
    class_db = pd.read_csv(DB / "per_class_model_database.csv")
    models = model_db.model.tolist()
    class_sets = {
        model: set(group.class_name.astype(str))
        for model, group in class_db.groupby("model")
    }
    ap = {
        (str(row.model), str(row.class_name)): float(row.ap50)
        for row in class_db.itertuples()
    }
    rng = random.Random(args.seed)
    trials: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []

    for source_model in ("Animals", "Food", "Sports"):
        source_classes = sorted(class_sets[source_model])
        if len(source_classes) != 10:
            raise RuntimeError(f"{source_model} has {len(source_classes)} classes")
        for trial in range(1, args.trials + 1):
            requested = sorted(rng.sample(source_classes, 5))
            mandatory = sorted(rng.sample(requested, args.mandatory_count))
            optional = sorted(set(requested) - set(mandatory))
            feasible = [model for model in models if set(mandatory) <= class_sets[model]]
            decision = model_db[model_db.model.isin(feasible)].copy()

            def utility(model: str) -> float:
                return float(np.mean([
                    ap.get((model, name), 0.0) for name in requested
                ]))

            decision["mandatory_mean_ap50"] = decision.model.map(
                lambda model: np.mean([ap[(model, name)] for name in mandatory])
            )
            decision["optional_coverage_count"] = decision.model.map(
                lambda model: len(set(optional) & class_sets[model])
            )
            decision["accuracy_utility"] = decision.model.map(utility)
            decision["normalized_accuracy"] = benefit(decision.accuracy_utility)
            decision["normalized_fps"] = benefit(decision.fps_mean)
            decision["normalized_power"] = cost(decision.running_power_w_mean)
            decision["equal_weight_score"] = (
                decision.normalized_accuracy + decision.normalized_fps
                + decision.normalized_power
            ) / 3
            scores = dict(zip(decision.model, decision.equal_weight_score))
            objective = -np.array([scores.get(model, 0.0) for model in models])
            coverage = np.array([
                [1.0 if name in class_sets[model] else 0.0 for model in models]
                for name in mandatory
            ])
            solution = milp(
                c=objective, integrality=np.ones(len(models)),
                bounds=Bounds(np.zeros(len(models)), np.ones(len(models))),
                constraints=[
                    LinearConstraint(np.ones((1, len(models))), 1, 1),
                    LinearConstraint(
                        coverage, np.ones(args.mandatory_count),
                        np.full(args.mandatory_count, np.inf),
                    ),
                ],
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            selected = models[int(np.argmax(solution.x))]
            chosen = decision[decision.model == selected].iloc[0]
            yolo = decision[decision.model == "YOLO11s_80class"].iloc[0]
            trials.append({
                "scenario": "semantic_10C5", "source_semantic_model": source_model,
                "trial": trial, "seed": args.seed,
                "source_classes": "|".join(source_classes),
                "requested_classes": "|".join(requested),
                "mandatory_classes": "|".join(mandatory),
                "optional_classes": "|".join(optional),
                "feasible_models": len(feasible),
                "feasible_model_names": "|".join(feasible),
                "selected_model": selected,
                "semantic_model_selected": selected == source_model,
                "selected_accuracy_utility": chosen.accuracy_utility,
                "selected_mandatory_mean_ap50": chosen.mandatory_mean_ap50,
                "selected_optional_coverage_count": int(chosen.optional_coverage_count),
                "selected_fps": chosen.fps_mean,
                "selected_running_power_w": chosen.running_power_w_mean,
                "selected_vram_mib": chosen.peak_allocated_vram_mib_mean,
                "equal_weight_score": chosen.equal_weight_score,
                "accuracy_delta_vs_yolo11s": chosen.accuracy_utility - yolo.accuracy_utility,
                "fps_delta_vs_yolo11s": chosen.fps_mean - yolo.fps_mean,
                "power_saved_vs_yolo11s_w": yolo.running_power_w_mean - chosen.running_power_w_mean,
                "power_saved_vs_yolo11s_percent": (
                    (yolo.running_power_w_mean - chosen.running_power_w_mean)
                    / yolo.running_power_w_mean * 100
                ),
                "vram_saved_vs_yolo11s_mib": (
                    yolo.peak_allocated_vram_mib_mean - chosen.peak_allocated_vram_mib_mean
                ),
                "vram_saved_vs_yolo11s_percent": (
                    (yolo.peak_allocated_vram_mib_mean - chosen.peak_allocated_vram_mib_mean)
                    / yolo.peak_allocated_vram_mib_mean * 100
                ),
                "solver_status": solution.message,
            })
            for candidate in decision.itertuples():
                candidates.append({
                    "source_semantic_model": source_model, "trial": trial,
                    "model": candidate.model,
                    "mandatory_mean_ap50": candidate.mandatory_mean_ap50,
                    "optional_coverage_count": int(candidate.optional_coverage_count),
                    "accuracy_utility": candidate.accuracy_utility,
                    "fps": candidate.fps_mean, "running_power_w": candidate.running_power_w_mean,
                    "normalized_accuracy": candidate.normalized_accuracy,
                    "normalized_fps": candidate.normalized_fps,
                    "normalized_power": candidate.normalized_power,
                    "equal_weight_score": candidate.equal_weight_score,
                    "selected": candidate.model == selected,
                })

    trials_frame = pd.DataFrame(trials)
    candidates_frame = pd.DataFrame(candidates)
    summary = (
        trials_frame.groupby("source_semantic_model", sort=False)
        .agg(
            trials=("trial", "size"),
            mean_feasible_models=("feasible_models", "mean"),
            semantic_model_selections=("semantic_model_selected", "sum"),
            yolo11s_selections=(
                "selected_model", lambda values: int((values == "YOLO11s_80class").sum())
            ),
            mean_accuracy_utility=("selected_accuracy_utility", "mean"),
            mean_fps=("selected_fps", "mean"),
            mean_running_power_w=("selected_running_power_w", "mean"),
            mean_power_saved_vs_yolo11s_percent=(
                "power_saved_vs_yolo11s_percent", "mean"
            ),
            mean_vram_saved_vs_yolo11s_percent=(
                "vram_saved_vs_yolo11s_percent", "mean"
            ),
        ).reset_index()
    )
    counts = (
        trials_frame.groupby(["source_semantic_model", "selected_model"])
        .size().rename("selections").reset_index()
    )
    trials_frame.to_csv(output / "semantic_10c5_trials.csv", index=False)
    candidates_frame.to_csv(output / "feasible_candidates_by_trial.csv", index=False)
    summary.to_csv(output / "semantic_10c5_summary.csv", index=False)
    counts.to_csv(output / "selection_counts.csv", index=False)
    (output / "experiment_config.json").write_text(json.dumps({
        "seed": args.seed, "trials_per_semantic_model": args.trials,
        "source_models": ["Animals", "Food", "Sports"],
        "requested_classes": 5, "mandatory_classes": args.mandatory_count,
        "optional_classes": 5 - args.mandatory_count,
        "candidate_models": "all 27 models",
        "hard_constraints": [
            "select exactly one model",
            f"cover all {args.mandatory_count} mandatory classes",
        ],
        "accuracy_utility": "mean AP50 over 5 requested classes; unsupported optional AP50=0",
        "criterion_weights": {"accuracy": 1/3, "FPS": 1/3, "running_power": 1/3},
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print("\nSELECTION COUNTS")
    print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
