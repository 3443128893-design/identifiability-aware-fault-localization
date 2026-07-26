"""Run the preregistered one-shot Circuit 5 external evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from develop_ieee8500_scale_invariant import normalize_rows
from generate_epri_ckt5_dataset import OUTPUT_PREFIX


ROOT = Path(__file__).resolve().parents[1]
FEATURES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_features.npy")
METADATA = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_metadata.csv")
BUSES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_buses.json")
PLACEMENTS = ROOT / "results" / "epri_ckt5_external_placements.json"
ZONE_MAP = ROOT / "results" / "epri_ckt5_topology_zones.json"
OUTPUT_CSV = ROOT / "results" / "epri_ckt5_external_results.csv"
OUTPUT_JSON = ROOT / "results" / "epri_ckt5_external_summary.json"
PREDICTIONS = ROOT / "results" / "epri_ckt5_external_test_predictions.csv"
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20260717


def predict_prototype(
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
    scores = evaluation_x @ centroids.T
    order = np.argsort(-scores, axis=1)
    return truth, classes[order[:, 0]], classes, order


def metrics(
    truth: np.ndarray,
    prediction: np.ndarray,
    classes: np.ndarray,
    order: np.ndarray,
    top_k: int,
) -> dict[str, float]:
    width = min(top_k, len(classes))
    top = float(
        np.mean(np.any(classes[order[:, :width]] == truth[:, None], axis=1))
    )
    return {
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(
            truth,
            prediction,
            labels=classes,
            average="macro",
            zero_division=0,
        ),
        f"top{top_k}_accuracy": top,
    }


def paired_bootstrap(
    truth: np.ndarray,
    frozen_prediction: np.ndarray,
    facility_prediction: np.ndarray,
    classes: np.ndarray,
) -> dict[str, object]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    differences = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        rows = rng.integers(0, len(truth), size=len(truth))
        frozen = f1_score(
            truth[rows],
            frozen_prediction[rows],
            labels=classes,
            average="macro",
            zero_division=0,
        )
        facility = f1_score(
            truth[rows],
            facility_prediction[rows],
            labels=classes,
            average="macro",
            zero_division=0,
        )
        differences[repeat] = frozen - facility
    lower, upper = np.quantile(differences, [0.025, 0.975])
    point = f1_score(
        truth,
        frozen_prediction,
        labels=classes,
        average="macro",
        zero_division=0,
    ) - f1_score(
        truth,
        facility_prediction,
        labels=classes,
        average="macro",
        zero_division=0,
    )
    return {
        "metric": "frozen minus facility zone Macro-F1",
        "point_difference": float(point),
        "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "seed": BOOTSTRAP_SEED,
        "confidence_level": 0.95,
        "lower": float(lower),
        "upper": float(upper),
        "support_rule_met": bool(point > 0 and lower > 0),
    }


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    bus_index = {bus: index for index, bus in enumerate(buses)}
    placement_report = json.loads(PLACEMENTS.read_text(encoding="utf-8"))
    if placement_report["validation_or_test_used"]:
        raise RuntimeError("Placement report indicates holdout leakage")
    zone_report = json.loads(ZONE_MAP.read_text(encoding="utf-8"))
    metadata = pd.read_csv(METADATA)
    fault = metadata["is_fault"] == 1
    metadata.loc[fault, "zone_label"] = metadata.loc[
        fault, "faulted_element"
    ].map(zone_report["line_to_zone"])
    if metadata.loc[fault, "zone_label"].isna().any():
        raise RuntimeError("Faulted line lacks a preregistered topology zone")
    metadata["zone_label"] = metadata["zone_label"].fillna(-1).astype(int)
    train = metadata.loc[(metadata["split"] == "train") & fault]
    features = np.load(FEATURES, mmap_mode="r")
    response = np.abs(features[..., 2]).sum(axis=2) / np.maximum(
        features[..., 5].sum(axis=2), 1
    )
    response = normalize_rows(np.asarray(response, dtype=np.float64))

    rows: list[dict[str, object]] = []
    confirmatory_predictions: dict[str, np.ndarray] = {}
    test_truth: np.ndarray | None = None
    test_classes: np.ndarray | None = None
    prediction_frame = metadata.loc[
        (metadata["split"] == "test") & fault,
        ["scenario_id", "faulted_element", "zone_label"],
    ].copy()
    for method, by_budget in placement_report["placements"].items():
        for budget_text, placement in by_budget.items():
            positions = [bus_index[bus] for bus in placement["sensors"]]
            for split in ("validation", "test"):
                evaluation = metadata.loc[(metadata["split"] == split) & fault]
                zone = predict_prototype(
                    response, train, evaluation, positions, "zone_label"
                )
                exact = predict_prototype(
                    response, train, evaluation, positions, "faulted_element"
                )
                zone_metrics = metrics(*zone, top_k=3)
                exact_metrics = metrics(*exact, top_k=10)
                rows.append(
                    {
                        "placement": method,
                        "budget": int(budget_text),
                        "split": split,
                        "zone_accuracy": zone_metrics["accuracy"],
                        "zone_macro_f1": zone_metrics["macro_f1"],
                        "zone_top3_accuracy": zone_metrics["top3_accuracy"],
                        "exact_line_accuracy": exact_metrics["accuracy"],
                        "exact_line_macro_f1": exact_metrics["macro_f1"],
                        "exact_line_top10_accuracy": exact_metrics[
                            "top10_accuracy"
                        ],
                    }
                )
                if split == "test" and int(budget_text) == placement_report["primary_budget"]:
                    if method in (
                        "frozen_zone_logdet_beta_0.10_tau_30",
                        "facility_coverage_tau_30",
                    ):
                        confirmatory_predictions[method] = zone[1]
                        prediction_frame[f"prediction_{method}"] = zone[1]
                        test_truth, test_classes = zone[0], zone[2]
            print(f"completed {method} budget={budget_text}", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_CSV, index=False)
    prediction_frame.to_csv(PREDICTIONS, index=False)
    if test_truth is None or test_classes is None or len(confirmatory_predictions) != 2:
        raise RuntimeError("Confirmatory predictions were not captured")
    bootstrap = paired_bootstrap(
        test_truth,
        confirmatory_predictions["frozen_zone_logdet_beta_0.10_tau_30"],
        confirmatory_predictions["facility_coverage_tau_30"],
        test_classes,
    )
    primary_budget = placement_report["primary_budget"]
    test_primary = frame.loc[(frame["split"] == "test") & (frame["budget"] == primary_budget)]
    fixed = test_primary.loc[~test_primary["placement"].str.startswith("random_")]
    random_rows = test_primary.loc[test_primary["placement"].str.startswith("random_")]
    summary = {
        "protocol_id": "phase7_epri_ckt5_external_v1",
        "one_shot_external_evaluation_completed": True,
        "test_scenarios": len(test_truth),
        "zones": len(test_classes),
        "primary_budget": primary_budget,
        "fixed_placement_test_results": fixed.to_dict(orient="records"),
        "random_50_test_summary": random_rows[
            [
                "zone_accuracy",
                "zone_macro_f1",
                "zone_top3_accuracy",
                "exact_line_top10_accuracy",
            ]
        ].agg(["mean", "std", "min", "max"]).to_dict(),
        "confirmatory_bootstrap": bootstrap,
        "conclusion": (
            "confirmatory hypothesis supported"
            if bootstrap["support_rule_met"]
            else "confirmatory hypothesis unsupported"
        ),
        "ieee123_locked_topology_accessed": False,
    }
    OUTPUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(fixed.to_string(index=False))
    print(json.dumps(bootstrap, indent=2))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {OUTPUT_JSON}")
    print(f"Wrote {PREDICTIONS}")


if __name__ == "__main__":
    main()
