"""Perform the one-time frozen IEEE 123 test-topology localization evaluation."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase5_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
BASE_PLACEMENTS = ROOT / "results" / "phase5_sensor_placements_extended.json"
TAU_PLACEMENTS = ROOT / "results" / "phase5_tau_sensor_placements.json"
FREEZE = ROOT / "results" / "method_freeze.json"
OUTPUT = ROOT / "results" / "phase5_locked_test_metrics.csv"
PREDICTIONS = ROOT / "results" / "phase5_locked_test_predictions.csv.gz"
BOOTSTRAP = ROOT / "results" / "phase5_locked_test_bootstrap.json"
SEEDS = (20260713, 20260714, 20260715, 20260716, 20260717)
BUDGET = "30"
BASELINE_METHODS = (
    "random",
    "mean_degree",
    "fisher_discriminability",
    "mutual_information",
    "mrmr_beta_0.5",
    "d_optimal",
    "facility_coverage",
)
SELECTED = "frozen_joint_alpha_0.25_tau_8"


def model(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )


def top_k_flags(
    truth: np.ndarray, probability: np.ndarray, classes: np.ndarray, k: int
) -> np.ndarray:
    indices = np.argpartition(probability, -k, axis=1)[:, -k:]
    return np.any(classes[indices] == truth[:, None], axis=1)


def bootstrap_differences(predictions: pd.DataFrame) -> dict[str, object]:
    rng = np.random.default_rng(20260713)
    truth_by_scenario = (
        predictions[["scenario_id", "truth"]]
        .drop_duplicates()
        .set_index("scenario_id")["truth"]
    )
    scenarios_by_class = {
        label: group.index.to_numpy()
        for label, group in truth_by_scenario.groupby(truth_by_scenario)
    }
    lookup = {
        (method, seed): group.set_index("scenario_id")["prediction"]
        for (method, seed), group in predictions.groupby(["placement", "seed"])
    }
    comparisons: dict[str, object] = {}
    for baseline in BASELINE_METHODS:
        differences = []
        for _ in range(1000):
            sampled = np.concatenate(
                [
                    rng.choice(scenarios, size=len(scenarios), replace=True)
                    for scenarios in scenarios_by_class.values()
                ]
            )
            truth = truth_by_scenario.loc[sampled].to_numpy()
            selected_scores, baseline_scores = [], []
            for seed in SEEDS:
                selected_scores.append(
                    f1_score(
                        truth,
                        lookup[(SELECTED, seed)].loc[sampled].to_numpy(),
                        average="macro",
                        zero_division=0,
                    )
                )
                baseline_scores.append(
                    f1_score(
                        truth,
                        lookup[(baseline, seed)].loc[sampled].to_numpy(),
                        average="macro",
                        zero_division=0,
                    )
                )
            differences.append(float(np.mean(selected_scores) - np.mean(baseline_scores)))
        values = np.array(differences)
        comparisons[baseline] = {
            "mean_macro_f1_difference": float(values.mean()),
            "paired_stratified_bootstrap_95ci": [
                float(np.quantile(values, 0.025)),
                float(np.quantile(values, 0.975)),
            ],
            "bootstrap_probability_difference_positive": float(np.mean(values > 0)),
            "replicates": 1000,
        }
    return comparisons


def main() -> None:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["selected_method"]["tau_hops"] != 8.0:
        raise RuntimeError("Frozen protocol does not match this test evaluator")
    archive = np.load(FEATURES)
    tensor, buses = archive["x"], archive["buses"]
    bus_index = {str(bus): index for index, bus in enumerate(buses)}
    row_lookup = {
        int(scenario): row for row, scenario in enumerate(archive["scenario_ids"])
    }
    metadata = pd.read_csv(METADATA).merge(
        pd.read_csv(SPLITS),
        on=["scenario_id", "topology_id", "is_fault", "faulted_element"],
        validate="one_to_one",
    )
    metadata["tensor_row"] = metadata["scenario_id"].map(row_lookup)
    train = metadata.loc[
        (metadata["split"] == "train")
        & (metadata["operational_prefault"] == 1)
        & (metadata["is_fault"] == 1)
    ]
    test = metadata.loc[
        (metadata["split"] == "test")
        & (metadata["operational_prefault"] == 1)
        & (metadata["is_fault"] == 1)
    ]
    if set(test["topology_id"]) != {"tie7_open_l105"}:
        raise RuntimeError("Unexpected locked test topology")
    base = json.loads(BASE_PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    tau = json.loads(TAU_PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    sensors_by_method = {
        method: base[method][BUDGET]["sensors"] for method in BASELINE_METHODS
    }
    sensors_by_method[SELECTED] = tau["submodular_tau_8"][BUDGET]["sensors"]

    train_rows = train["tensor_row"].to_numpy(dtype=int)
    test_rows = test["tensor_row"].to_numpy(dtype=int)
    y_train = train["faulted_element"].to_numpy()
    y_test = test["faulted_element"].to_numpy()
    metrics: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    started = time.perf_counter()
    total = len(sensors_by_method) * len(SEEDS)
    completed = 0
    for placement, sensors in sensors_by_method.items():
        selected_indices = [bus_index[bus] for bus in sensors]
        x_train = tensor[train_rows][:, selected_indices].reshape(len(train), -1)
        x_test = tensor[test_rows][:, selected_indices].reshape(len(test), -1)
        for seed in SEEDS:
            classifier = model(seed)
            classifier.fit(x_train, y_train)
            probability = classifier.predict_proba(x_test)
            prediction = classifier.classes_[np.argmax(probability, axis=1)]
            top3 = top_k_flags(y_test, probability, classifier.classes_, 3)
            metrics.append(
                {
                    "placement": placement,
                    "budget": int(BUDGET),
                    "seed": seed,
                    "accuracy": accuracy_score(y_test, prediction),
                    "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
                    "macro_f1": f1_score(
                        y_test, prediction, average="macro", zero_division=0
                    ),
                    "top3_accuracy": float(top3.mean()),
                }
            )
            prediction_rows.append(
                pd.DataFrame(
                    {
                        "scenario_id": test["scenario_id"].to_numpy(),
                        "truth": y_test,
                        "placement": placement,
                        "seed": seed,
                        "prediction": prediction,
                        "correct": prediction == y_test,
                        "top3_correct": top3,
                    }
                )
            )
            completed += 1
            print(f"completed locked model {completed}/{total}", flush=True)
    metric_frame = pd.DataFrame(metrics)
    prediction_frame = pd.concat(prediction_rows, ignore_index=True)
    metric_frame.to_csv(OUTPUT, index=False)
    with gzip.open(PREDICTIONS, "wt", newline="", encoding="utf-8") as handle:
        prediction_frame.to_csv(handle, index=False)
    comparisons = bootstrap_differences(prediction_frame)
    aggregate = (
        metric_frame.groupby("placement")
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            top3_mean=("top3_accuracy", "mean"),
            top3_std=("top3_accuracy", "std"),
        )
        .sort_values("macro_f1_mean", ascending=False)
    )
    report = {
        "evaluation": "one-time locked IEEE 123 test topology",
        "topology": "tie7_open_l105",
        "operational_test_faults": len(test),
        "model_seeds": list(SEEDS),
        "elapsed_seconds": time.perf_counter() - started,
        "aggregate": aggregate.reset_index().to_dict(orient="records"),
        "paired_bootstrap_selected_minus_baseline": comparisons,
        "post_test_retuning_allowed": False,
    }
    BOOTSTRAP.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(aggregate.to_string())
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {PREDICTIONS}")
    print(f"Wrote {BOOTSTRAP}")


if __name__ == "__main__":
    main()
