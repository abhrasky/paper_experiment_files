#!/usr/bin/env python3
"""Test ICAS hierarchy using requirements mixed from two smaller models."""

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
OUT = DB / "hierarchical_mixed_ilp_tests"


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
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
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
    scenarios = [
        ("10C5", "C10_1", "C10_2", 5, "C20_1"),
        ("10C5", "C10_3", "C10_4", 5, "C20_2"),
        ("10C5", "C10_5", "C10_6", 5, "C20_3"),
        ("10C5", "C10_7", "C10_8", 5, "C20_4"),
        ("20C10", "C20_1", "C20_2", 10, "C40_1"),
        ("20C10", "C20_3", "C20_4", 10, "C40_2"),
        ("40C20", "C40_1", "C40_2", 20, "YOLO11s_80class"),
    ]
    rng = random.Random(args.seed)
    trials: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []

    for scenario, source_a, source_b, per_source, expected_parent in scenarios:
        overlap = class_sets[source_a] & class_sets[source_b]
        if overlap:
            raise RuntimeError(f"{source_a}/{source_b} overlap: {sorted(overlap)}")
        requested_count = per_source * 2
        mandatory_count = round(requested_count * 0.8)
        for trial in range(1, args.trials + 1):
            from_a = sorted(rng.sample(sorted(class_sets[source_a]), per_source))
            from_b = sorted(rng.sample(sorted(class_sets[source_b]), per_source))
            requested = sorted(from_a + from_b)
            mandatory = sorted(rng.sample(requested, mandatory_count))
            optional = sorted(set(requested) - set(mandatory))
            feasible = [model for model in models if set(mandatory) <= class_sets[model]]
            decision = model_db[model_db.model.isin(feasible)].copy()

            def utility(model: str) -> float:
                # Mean utility over all requested classes; an unsupported
                # optional class contributes zero.
                return float(np.mean([
                    ap.get((model, class_name), 0.0) for class_name in requested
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
            constraints = [
                LinearConstraint(np.ones((1, len(models))), 1, 1),
                LinearConstraint(
                    coverage, np.ones(mandatory_count), np.full(mandatory_count, np.inf)
                ),
            ]
            solution = milp(
                c=objective, integrality=np.ones(len(models)),
                bounds=Bounds(np.zeros(len(models)), np.ones(len(models))),
                constraints=constraints,
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            selected = models[int(np.argmax(solution.x))]
            chosen = decision[decision.model == selected].iloc[0]
            yolo = decision[decision.model == "YOLO11s_80class"].iloc[0]
            pair = f"{source_a}+{source_b}"
            trials.append({
                "scenario": scenario, "source_pair": pair,
                "source_model_a": source_a, "source_model_b": source_b,
                "classes_sampled_per_source": per_source,
                "requested_class_count": requested_count,
                "mandatory_class_count": mandatory_count,
                "optional_class_count": requested_count - mandatory_count,
                "expected_parent_model": expected_parent,
                "trial": trial, "seed": args.seed,
                "classes_from_a": "|".join(from_a), "classes_from_b": "|".join(from_b),
                "requested_classes": "|".join(requested),
                "mandatory_classes": "|".join(mandatory),
                "optional_classes": "|".join(optional),
                "feasible_models": len(feasible),
                "feasible_model_names": "|".join(feasible),
                "selected_model": selected,
                "selected_is_expected_parent": selected == expected_parent,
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
                    "scenario": scenario, "source_pair": pair, "trial": trial,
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
        trials_frame.groupby(["scenario", "source_pair", "expected_parent_model"], sort=False)
        .agg(
            trials=("trial", "size"),
            mean_feasible_models=("feasible_models", "mean"),
            expected_parent_selections=("selected_is_expected_parent", "sum"),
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
    selection_counts = (
        trials_frame.groupby(["scenario", "source_pair", "selected_model"])
        .size().rename("selections").reset_index()
    )
    trials_frame.to_csv(OUT / "hierarchical_mixed_trials.csv", index=False)
    candidates_frame.to_csv(OUT / "feasible_candidates_by_trial.csv", index=False)
    summary.to_csv(OUT / "hierarchical_mixed_summary.csv", index=False)
    selection_counts.to_csv(OUT / "selection_counts.csv", index=False)
    (OUT / "experiment_config.json").write_text(json.dumps({
        "seed": args.seed, "trials_per_pair": args.trials,
        "candidate_models": "all 27 models",
        "mandatory_fraction": 0.8,
        "scenarios": [
            "10C5: 5 random classes from each of two sibling C10 models",
            "20C10: 10 random classes from each of two sibling C20 models",
            "40C20: 20 random classes from each C40 model",
        ],
        "hard_constraints": ["select exactly one model", "cover every mandatory class"],
        "accuracy_utility": "mean AP50 over requested classes; unsupported optional AP50=0",
        "criterion_weights": {"accuracy": 1/3, "FPS": 1/3, "running_power": 1/3},
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print("\nSELECTION COUNTS")
    print(selection_counts.to_string(index=False))


if __name__ == "__main__":
    main()
