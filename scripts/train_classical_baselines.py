"""Train traditional detection and faulted-section classifiers on train/validation."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase4_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase3_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase3_split_manifest.csv"
PLACEMENTS = ROOT / "results" / "phase4_sensor_placements.json"
OUTPUT_CSV = ROOT / "results" / "phase4_classical_baselines.csv"
OUTPUT_JSON = ROOT / "results" / "phase4_classical_summary.json"


def top_k_accuracy(
    truth: np.ndarray, probabilities: np.ndarray, classes: np.ndarray, k: int
) -> float:
    top_indices = np.argpartition(probabilities, -k, axis=1)[:, -k:]
    top_classes = classes[top_indices]
    return float(np.mean([label in row for label, row in zip(truth, top_classes)]))


def feature_matrix(
    tensor: np.ndarray,
    buses: np.ndarray,
    sensors: list[str],
) -> np.ndarray:
    index = {str(bus): position for position, bus in enumerate(buses)}
    positions = [index[bus] for bus in sensors]
    return tensor[:, positions, :, :].reshape(len(tensor), -1)


def models() -> dict[str, object]:
    return {
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=1500,
                random_state=20260713,
                solver="lbfgs",
            ),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            max_features="sqrt",
            n_jobs=-1,
            random_state=20260713,
        ),
    }


def main() -> None:
    archive = np.load(FEATURES)
    scenario_ids = archive["scenario_ids"]
    buses = archive["buses"]
    tensor = archive["x"]
    row_by_scenario = {int(value): index for index, value in enumerate(scenario_ids)}
    metadata = pd.read_csv(METADATA).merge(
        pd.read_csv(SPLITS)[["scenario_id", "split"]],
        on="scenario_id",
        validate="one_to_one",
    )
    metadata["tensor_row"] = metadata["scenario_id"].map(row_by_scenario)
    train = metadata.loc[metadata["split"] == "train"].copy()
    validation = metadata.loc[metadata["split"] == "validation"].copy()
    if (metadata["split"] == "test").sum() == 0:
        raise RuntimeError("Expected a locked test split")
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))

    results: list[dict[str, object]] = []
    for placement_method, budget_data in placements["placements"].items():
        for budget_text, placement in budget_data.items():
            sensors = placement["sensors"]
            x = feature_matrix(tensor, buses, sensors)
            train_rows = train["tensor_row"].to_numpy(dtype=int)
            validation_rows = validation["tensor_row"].to_numpy(dtype=int)

            for model_name, model in models().items():
                started = time.perf_counter()
                model.fit(x[train_rows], train["is_fault"].to_numpy())
                detection_prediction = model.predict(x[validation_rows])
                detection_probability = model.predict_proba(x[validation_rows])[:, 1]
                detection_seconds = time.perf_counter() - started
                results.append(
                    {
                        "task": "fault_detection",
                        "placement": placement_method,
                        "budget": int(budget_text),
                        "model": model_name,
                        "accuracy": accuracy_score(
                            validation["is_fault"], detection_prediction
                        ),
                        "balanced_accuracy": balanced_accuracy_score(
                            validation["is_fault"], detection_prediction
                        ),
                        "macro_f1": f1_score(
                            validation["is_fault"], detection_prediction, average="macro"
                        ),
                        "top3_accuracy": "",
                        "roc_auc": roc_auc_score(
                            validation["is_fault"], detection_probability
                        ),
                        "fit_predict_seconds": detection_seconds,
                    }
                )

                train_fault = train.loc[train["is_fault"] == 1]
                validation_fault = validation.loc[validation["is_fault"] == 1]
                train_fault_rows = train_fault["tensor_row"].to_numpy(dtype=int)
                validation_fault_rows = validation_fault["tensor_row"].to_numpy(dtype=int)
                localization_model = models()[model_name]
                started = time.perf_counter()
                localization_model.fit(
                    x[train_fault_rows], train_fault["faulted_element"].to_numpy()
                )
                localization_prediction = localization_model.predict(x[validation_fault_rows])
                localization_probability = localization_model.predict_proba(
                    x[validation_fault_rows]
                )
                localization_seconds = time.perf_counter() - started
                classes = localization_model.classes_
                results.append(
                    {
                        "task": "faulted_section",
                        "placement": placement_method,
                        "budget": int(budget_text),
                        "model": model_name,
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
                            classes,
                            3,
                        ),
                        "roc_auc": "",
                        "fit_predict_seconds": localization_seconds,
                    }
                )
            print(f"completed placement={placement_method} budget={budget_text}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    frame = pd.DataFrame(results)
    localization = frame.loc[frame["task"] == "faulted_section"].copy()
    localization["macro_f1"] = pd.to_numeric(localization["macro_f1"])
    best_rows = localization.sort_values("macro_f1", ascending=False).head(10)
    summary = {
        "result_rows": len(results),
        "models": ["logistic", "random_forest"],
        "placements": sorted(placements["placements"]),
        "budgets": placements["budgets"],
        "selection_split": "validation topology only",
        "test_split_evaluated": False,
        "best_validation_faulted_section": best_rows.to_dict(orient="records"),
    }
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(best_rows.to_string(index=False))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()

