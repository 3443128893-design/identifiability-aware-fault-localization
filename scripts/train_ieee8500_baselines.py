"""Train IEEE 8500 external-validation baselines on fixed sensor placements."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from generate_ieee8500_dataset import OUTPUT_PREFIX


ROOT = Path(__file__).resolve().parents[1]
FEATURES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_features.npy")
METADATA = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_metadata.csv")
BUSES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_buses.json")
PLACEMENTS = ROOT / "results" / "ieee8500_sensor_placements.json"
OUTPUT = ROOT / "results" / "ieee8500_external_baselines.csv"
SUMMARY = ROOT / "results" / "ieee8500_external_summary.json"
SEED = 20260713


def model(class_weight: str | None = "balanced") -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=250,
        class_weight=class_weight,
        max_features="sqrt",
        n_jobs=-1,
        random_state=SEED,
    )


def top_k(
    truth: np.ndarray, probability: np.ndarray, classes: np.ndarray, k: int
) -> float:
    k = min(k, probability.shape[1])
    indices = np.argpartition(probability, -k, axis=1)[:, -k:]
    return float(np.mean(np.any(classes[indices] == truth[:, None], axis=1)))


def mean_reciprocal_rank(
    truth: np.ndarray, probability: np.ndarray, classes: np.ndarray
) -> float:
    order = np.argsort(-probability, axis=1)
    ranked = classes[order]
    ranks = np.argmax(ranked == truth[:, None], axis=1) + 1
    return float(np.mean(1.0 / ranks))


def main() -> None:
    features = np.load(FEATURES, mmap_mode="r")
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    bus_index = {bus: index for index, bus in enumerate(buses)}
    metadata = pd.read_csv(METADATA)
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))
    train = metadata.loc[metadata["split"] == "train"]
    train_fault = train.loc[train["is_fault"] == 1]
    train_rows = train["scenario_id"].to_numpy(dtype=int)
    train_fault_rows = train_fault["scenario_id"].to_numpy(dtype=int)
    y_train_fault = train_fault["faulted_element"].astype(str).to_numpy(dtype=object)
    results: list[dict[str, object]] = []
    total = len(placements["placements"]) * len(placements["budgets"])
    completed = 0
    for placement_name, budgets in placements["placements"].items():
        for budget_text, placement in budgets.items():
            selected = [bus_index[bus] for bus in placement["sensors"]]
            x = features[:, selected].reshape(len(features), -1)
            started = time.perf_counter()
            detector = model()
            detector.fit(x[train_rows], train["is_fault"].to_numpy())
            # Every external line class has exactly eight training samples, so
            # localization is already class-balanced. Avoid a scikit-learn
            # class-weight edge case for the numeric-looking string label 293471.
            localizer = model(class_weight=None)
            localizer.fit(x[train_fault_rows], y_train_fault)
            for split in ("validation", "test"):
                evaluation = metadata.loc[metadata["split"] == split]
                evaluation_rows = evaluation["scenario_id"].to_numpy(dtype=int)
                detection_probability = detector.predict_proba(x[evaluation_rows])[:, 1]
                detection_prediction = detection_probability >= 0.5
                results.append(
                    {
                        "task": "fault_detection",
                        "split": split,
                        "placement": placement_name,
                        "budget": int(budget_text),
                        "accuracy": accuracy_score(
                            evaluation["is_fault"], detection_prediction
                        ),
                        "balanced_accuracy": balanced_accuracy_score(
                            evaluation["is_fault"], detection_prediction
                        ),
                        "macro_f1": f1_score(
                            evaluation["is_fault"],
                            detection_prediction,
                            average="macro",
                        ),
                        "top3_accuracy": np.nan,
                        "top5_accuracy": np.nan,
                        "top10_accuracy": np.nan,
                        "mean_reciprocal_rank": np.nan,
                        "roc_auc": roc_auc_score(
                            evaluation["is_fault"], detection_probability
                        ),
                    }
                )
                evaluation_fault = evaluation.loc[evaluation["is_fault"] == 1]
                fault_rows = evaluation_fault["scenario_id"].to_numpy(dtype=int)
                probability = localizer.predict_proba(x[fault_rows])
                prediction = localizer.classes_[np.argmax(probability, axis=1)]
                truth = (
                    evaluation_fault["faulted_element"]
                    .astype(str)
                    .to_numpy(dtype=object)
                )
                results.append(
                    {
                        "task": "faulted_section",
                        "split": split,
                        "placement": placement_name,
                        "budget": int(budget_text),
                        "accuracy": accuracy_score(truth, prediction),
                        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
                        "macro_f1": f1_score(
                            truth, prediction, average="macro", zero_division=0
                        ),
                        "top3_accuracy": top_k(
                            truth, probability, localizer.classes_, 3
                        ),
                        "top5_accuracy": top_k(
                            truth, probability, localizer.classes_, 5
                        ),
                        "top10_accuracy": top_k(
                            truth, probability, localizer.classes_, 10
                        ),
                        "mean_reciprocal_rank": mean_reciprocal_rank(
                            truth, probability, localizer.classes_
                        ),
                        "roc_auc": np.nan,
                    }
                )
            completed += 1
            print(
                f"[{completed}/{total}] {placement_name} budget={budget_text} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    frame = pd.DataFrame(results)
    frame.to_csv(OUTPUT, index=False)
    test_localization = frame.loc[
        (frame["task"] == "faulted_section") & (frame["split"] == "test")
    ].sort_values("macro_f1", ascending=False)
    report = {
        "dataset_version": "ieee8500_external_v1",
        "train_rows": len(train),
        "validation_rows": int((metadata["split"] == "validation").sum()),
        "test_rows": int((metadata["split"] == "test").sum()),
        "faulted_line_classes": int(train_fault["faulted_element"].nunique()),
        "alpha_tuned_on_external_data": False,
        "best_external_test_localization": test_localization.head(10).to_dict(
            orient="records"
        ),
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(test_localization.head(10).to_string(index=False))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
