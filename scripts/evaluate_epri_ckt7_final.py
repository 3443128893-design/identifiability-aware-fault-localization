"""Run the preregistered final one-shot Circuit 7 evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from develop_ieee8500_scale_invariant import normalize_rows


ROOT = Path(__file__).resolve().parents[1]
PREFIX = ROOT / "data" / "processed" / "epri_ckt7_final_external"
FEATURES = PREFIX.with_name(PREFIX.name + "_features.npy")
METADATA = PREFIX.with_name(PREFIX.name + "_metadata.csv")
BUSES = PREFIX.with_name(PREFIX.name + "_buses.json")
PLACEMENTS = ROOT / "results" / "epri_ckt7_final_placements.json"
ZONE_MAP = ROOT / "results" / "epri_ckt7_topology_zones.json"
OUTPUT_CSV = ROOT / "results" / "epri_ckt7_final_results.csv"
OUTPUT_JSON = ROOT / "results" / "epri_ckt7_final_summary.json"
PREDICTIONS = ROOT / "results" / "epri_ckt7_final_test_predictions.csv"


def predict(
    response: np.ndarray,
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    positions: list[int],
    label_column: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x = normalize_rows(
        response[train["scenario_id"].to_numpy(dtype=int)][:, positions]
    )
    evaluation_x = normalize_rows(
        response[evaluation["scenario_id"].to_numpy(dtype=int)][:, positions]
    )
    train_labels = train[label_column].astype(str).to_numpy()
    truth = evaluation[label_column].astype(str).to_numpy()
    classes = np.array(sorted(np.unique(train_labels)))
    centroids = normalize_rows(
        np.stack([train_x[train_labels == label].mean(axis=0) for label in classes])
    )
    order = np.argsort(-(evaluation_x @ centroids.T), axis=1)
    return truth, classes[order[:, 0]], classes, order


def metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    classes: np.ndarray,
    order: np.ndarray,
    top_k: int,
) -> dict[str, float]:
    width = min(top_k, len(classes))
    return {
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(
            truth,
            prediction,
            labels=classes,
            average="macro",
            zero_division=0,
        ),
        f"top{top_k}_accuracy": float(
            np.mean(np.any(classes[order[:, :width]] == truth[:, None], axis=1))
        ),
    }


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    bus_index = {bus: index for index, bus in enumerate(buses)}
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))
    if placements["placement_uses_measurements_or_labels"]:
        raise RuntimeError("Final placement is not topology-only")
    if placements["validation_or_test_used"]:
        raise RuntimeError("Final placement indicates holdout leakage")
    zone_map = json.loads(ZONE_MAP.read_text(encoding="utf-8"))["line_to_zone"]
    metadata = pd.read_csv(METADATA)
    fault = metadata["is_fault"] == 1
    metadata.loc[fault, "zone_label"] = metadata.loc[
        fault, "faulted_element"
    ].map(zone_map)
    if metadata.loc[fault, "zone_label"].isna().any():
        raise RuntimeError("Circuit 7 faulted line lacks a topology zone")
    metadata["zone_label"] = metadata["zone_label"].fillna(-1).astype(int)
    train = metadata.loc[(metadata["split"] == "train") & fault]
    features = np.load(FEATURES, mmap_mode="r")
    response = np.abs(features[..., 2]).sum(axis=2) / np.maximum(
        features[..., 5].sum(axis=2), 1
    )
    response = normalize_rows(np.asarray(response, dtype=np.float64))

    rows: list[dict[str, object]] = []
    facility_test_prediction: np.ndarray | None = None
    for method, by_budget in placements["placements"].items():
        budget_text, placement = next(iter(by_budget.items()))
        positions = [bus_index[bus] for bus in placement["sensors"]]
        for split in ("validation", "test"):
            evaluation = metadata.loc[(metadata["split"] == split) & fault]
            zone_values = predict(
                response, train, evaluation, positions, "zone_label"
            )
            line_values = predict(
                response, train, evaluation, positions, "faulted_element"
            )
            zone = metrics(*zone_values, top_k=3)
            line = metrics(*line_values, top_k=10)
            rows.append(
                {
                    "placement": method,
                    "budget": int(budget_text),
                    "split": split,
                    "zone_accuracy": zone["accuracy"],
                    "zone_macro_f1": zone["macro_f1"],
                    "zone_top3_accuracy": zone["top3_accuracy"],
                    "exact_line_accuracy": line["accuracy"],
                    "exact_line_macro_f1": line["macro_f1"],
                    "exact_line_top10_accuracy": line["top10_accuracy"],
                }
            )
            if method == "facility_coverage_tau_30" and split == "test":
                facility_test_prediction = zone_values[1]
                prediction_frame = evaluation[
                    ["scenario_id", "faulted_element", "zone_label"]
                ].copy()
                prediction_frame["predicted_zone"] = zone_values[1]
                prediction_frame["predicted_line"] = line_values[1]
                prediction_frame.to_csv(PREDICTIONS, index=False)
        print(f"completed {method}", flush=True)
    if facility_test_prediction is None:
        raise RuntimeError("Facility test prediction was not generated")
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_CSV, index=False)
    test = frame.loc[frame["split"] == "test"]
    facility = test.loc[test["placement"] == "facility_coverage_tau_30"].iloc[0]
    degree = test.loc[test["placement"] == "degree_ranking"].iloc[0]
    random_rows = test.loc[test["placement"].str.startswith("random_")]
    random_median = float(random_rows["zone_macro_f1"].median())
    absolute_rule = bool(
        facility["zone_macro_f1"] >= 0.30
        and facility["zone_top3_accuracy"] >= 0.70
    )
    placement_rule = bool(facility["zone_macro_f1"] > random_median)
    hierarchy_rule = bool(
        facility["zone_macro_f1"] >= 3.0 * facility["exact_line_macro_f1"]
    )
    summary = {
        "protocol_id": "phase8_epri_ckt7_final_external_v1",
        "one_shot_final_external_evaluation_completed": True,
        "facility_test_results": facility.to_dict(),
        "degree_test_results": degree.to_dict(),
        "random_50_test_summary": random_rows[
            [
                "zone_accuracy",
                "zone_macro_f1",
                "zone_top3_accuracy",
                "exact_line_macro_f1",
                "exact_line_top10_accuracy",
            ]
        ].agg(["mean", "std", "median", "min", "max"]).to_dict(),
        "rules": {
            "absolute_rule_met": absolute_rule,
            "placement_rule_met": placement_rule,
            "hierarchy_descriptive_rule_met": hierarchy_rule,
            "random_zone_macro_f1_median": random_median,
            "overall_support_rule_met": bool(
                absolute_rule and placement_rule and hierarchy_rule
            ),
        },
        "ieee123_locked_topology_accessed": False,
    }
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(facility.to_string())
    print(json.dumps(summary["rules"], indent=2))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {OUTPUT_JSON}")
    print(f"Wrote {PREDICTIONS}")


if __name__ == "__main__":
    main()
