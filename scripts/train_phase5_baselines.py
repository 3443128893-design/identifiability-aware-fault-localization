"""Evaluate phase-5 sensor placements without accessing the locked test split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase5_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
PLACEMENTS = ROOT / "results" / "phase5_sensor_placements.json"
OUTPUT_CSV = ROOT / "results" / "phase5_classical_baselines.csv"
OUTPUT_JSON = ROOT / "results" / "phase5_classical_summary.json"
SEED = 20260713


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--placements", type=Path, default=PLACEMENTS)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument(
        "--methods",
        nargs="*",
        help="Optional placement-method subset; defaults to every method in the file",
    )
    return parser.parse_args()


def feature_matrix(
    tensor: np.ndarray, buses: np.ndarray, sensors: list[str]
) -> np.ndarray:
    positions_by_bus = {str(bus): position for position, bus in enumerate(buses)}
    positions = [positions_by_bus[bus] for bus in sensors]
    return tensor[:, positions, :, :].reshape(len(tensor), -1)


def model() -> ExtraTreesClassifier:
    # ExtraTrees is a strong, CPU-friendly baseline; the same settings are used
    # for every placement so that the comparison isolates sensor selection.
    return ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_features="sqrt",
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=SEED,
    )


def top_k_accuracy(
    truth: np.ndarray, probabilities: np.ndarray, classes: np.ndarray, k: int
) -> float:
    k = min(k, probabilities.shape[1])
    top_indices = np.argpartition(probabilities, -k, axis=1)[:, -k:]
    return float(np.mean(np.any(classes[top_indices] == truth[:, None], axis=1)))


def main() -> None:
    args = parse_args()
    archive = np.load(args.features)
    scenario_ids = archive["scenario_ids"]
    buses = archive["buses"]
    tensor = archive["x"]
    row_by_scenario = {int(value): index for index, value in enumerate(scenario_ids)}

    metadata = pd.read_csv(args.metadata).merge(
        pd.read_csv(args.splits),
        on=["scenario_id", "topology_id", "is_fault", "faulted_element"],
        validate="one_to_one",
    )
    metadata["tensor_row"] = metadata["scenario_id"].map(row_by_scenario)
    development = metadata.loc[
        metadata["split"].isin(["train", "validation"])
        & (metadata["operational_prefault"] == 1)
    ].copy()
    if development.empty or set(development["split"]) != {"train", "validation"}:
        raise RuntimeError("Development data must contain train and validation rows")
    if (development["split"] == "test").any():
        raise RuntimeError("Locked test rows entered the development data")

    train = development.loc[development["split"] == "train"]
    validation = development.loc[development["split"] == "validation"]
    train_rows = train["tensor_row"].to_numpy(dtype=int)
    validation_rows = validation["tensor_row"].to_numpy(dtype=int)
    train_fault = train.loc[train["is_fault"] == 1]
    validation_fault = validation.loc[validation["is_fault"] == 1]
    train_fault_rows = train_fault["tensor_row"].to_numpy(dtype=int)
    validation_fault_rows = validation_fault["tensor_row"].to_numpy(dtype=int)
    placements = json.loads(args.placements.read_text(encoding="utf-8"))
    placement_items = placements["placements"].items()
    if args.methods:
        requested = set(args.methods)
        missing = requested - set(placements["placements"])
        if missing:
            raise ValueError(f"Unknown placement methods: {sorted(missing)}")
        placement_items = [
            item for item in placement_items if item[0] in requested
        ]

    results: list[dict[str, object]] = []
    placement_items = list(placement_items)
    total = len(placement_items) * len(placements["budgets"])
    completed = 0
    for placement_name, budget_data in placement_items:
        for budget_text, placement in budget_data.items():
            started = time.perf_counter()
            x = feature_matrix(tensor, buses, placement["sensors"])

            detector = model()
            detector.fit(x[train_rows], train["is_fault"].to_numpy())
            detection_prediction = detector.predict(x[validation_rows])
            detection_probability = detector.predict_proba(x[validation_rows])[:, 1]
            results.append(
                {
                    "task": "fault_detection",
                    "placement": placement_name,
                    "budget": int(budget_text),
                    "model": "extra_trees",
                    "accuracy": accuracy_score(
                        validation["is_fault"], detection_prediction
                    ),
                    "balanced_accuracy": balanced_accuracy_score(
                        validation["is_fault"], detection_prediction
                    ),
                    "macro_f1": f1_score(
                        validation["is_fault"], detection_prediction, average="macro"
                    ),
                    "top3_accuracy": np.nan,
                    "roc_auc": roc_auc_score(
                        validation["is_fault"], detection_probability
                    ),
                    "fit_predict_seconds": np.nan,
                }
            )

            localizer = model()
            localizer.fit(
                x[train_fault_rows], train_fault["faulted_element"].to_numpy()
            )
            localization_prediction = localizer.predict(x[validation_fault_rows])
            localization_probability = localizer.predict_proba(
                x[validation_fault_rows]
            )
            elapsed = time.perf_counter() - started
            results.append(
                {
                    "task": "faulted_section",
                    "placement": placement_name,
                    "budget": int(budget_text),
                    "model": "extra_trees",
                    "accuracy": accuracy_score(
                        validation_fault["faulted_element"], localization_prediction
                    ),
                    "balanced_accuracy": balanced_accuracy_score(
                        validation_fault["faulted_element"], localization_prediction
                    ),
                    "macro_f1": f1_score(
                        validation_fault["faulted_element"],
                        localization_prediction,
                        average="macro",
                        zero_division=0,
                    ),
                    "top3_accuracy": top_k_accuracy(
                        validation_fault["faulted_element"].to_numpy(),
                        localization_probability,
                        localizer.classes_,
                        3,
                    ),
                    "roc_auc": np.nan,
                    "fit_predict_seconds": elapsed,
                }
            )
            completed += 1
            print(
                f"[{completed:02d}/{total}] placement={placement_name} "
                f"budget={budget_text} elapsed={elapsed:.1f}s",
                flush=True,
            )

    frame = pd.DataFrame(results)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_csv, index=False)
    localization = frame.loc[frame["task"] == "faulted_section"].sort_values(
        "macro_f1", ascending=False
    )
    detection = frame.loc[frame["task"] == "fault_detection"].sort_values(
        "macro_f1", ascending=False
    )
    summary = {
        "dataset_version": "ieee123_phase5_robust_v1",
        "development_filter": "operational_prefault == 1",
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_split_evaluated": False,
        "comparisons": total,
        "best_validation_localization": localization.head(10).to_dict(
            orient="records"
        ),
        "best_validation_detection": detection.head(10).to_dict(orient="records"),
    }
    args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(localization.head(10).to_string(index=False))
    print(f"Wrote {args.output_csv}")
    print(f"Wrote {args.output_json}")


if __name__ == "__main__":
    main()
