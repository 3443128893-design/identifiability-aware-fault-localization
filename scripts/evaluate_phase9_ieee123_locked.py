"""Evaluate the final topology-only method on the untouched IEEE 123 topology."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "phase9_ieee123_locked_metrics.csv"
SUMMARY = ROOT / "results" / "phase9_ieee123_locked_summary.json"
MODEL_SEEDS = (20260713, 20260714, 20260715, 20260716, 20260717)
BUDGET = "30"
METHODS = (
    "facility_tau8",
    "random",
    "mean_degree",
    "fisher_discriminability",
    "submodular_alpha_0.25_tau_3",
    "zone_logdet_beta_0.10_tau_8",
)
DATASETS = (
    {
        "simulation_seed": 20260713,
        "features": "data/processed/phase5_dense_features.npz",
        "metadata": "data/interim/ieee123_phase5_metadata.csv",
        "splits": "data/processed/phase5_split_manifest.csv",
        "base_placements": "results/phase5_sensor_placements.json",
        "zone_placements": "results/phase5_zone_logdet_placements.json",
    },
    {
        "simulation_seed": 20260714,
        "features": "data/processed/phase5_seed2_dense_features.npz",
        "metadata": "data/interim/ieee123_phase5_seed2_metadata.csv",
        "splits": "data/processed/phase5_seed2_split_manifest.csv",
        "base_placements": "results/phase5_seed2_sensor_placements.json",
        "zone_placements": "results/phase5_seed2_zone_logdet_placements.json",
    },
    {
        "simulation_seed": 20260715,
        "features": "data/processed/phase5_seed3_dense_features.npz",
        "metadata": "data/interim/ieee123_phase5_seed3_metadata.csv",
        "splits": "data/processed/phase5_seed3_split_manifest.csv",
        "base_placements": "results/phase5_seed3_sensor_placements.json",
        "zone_placements": "results/phase5_seed3_zone_logdet_placements.json",
    },
)


def model(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )


def top3(
    truth: np.ndarray, probability: np.ndarray, classes: np.ndarray
) -> float:
    indices = np.argpartition(probability, -3, axis=1)[:, -3:]
    return float(np.mean(np.any(classes[indices] == truth[:, None], axis=1)))


def paired_bootstrap(frame: pd.DataFrame) -> dict[str, object]:
    rng = np.random.default_rng(20260719)
    pivot = frame.pivot_table(
        index=["simulation_seed", "model_seed"],
        columns="placement",
        values="macro_f1",
    )
    report: dict[str, object] = {}
    selected = pivot["facility_tau8"].to_numpy()
    for baseline in METHODS[1:]:
        differences = selected - pivot[baseline].to_numpy()
        bootstrap = np.empty(10_000, dtype=float)
        for repeat in range(len(bootstrap)):
            rows = rng.integers(0, len(differences), size=len(differences))
            bootstrap[repeat] = differences[rows].mean()
        report[baseline] = {
            "point_mean_difference": float(differences.mean()),
            "paired_bootstrap_95ci": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
            "probability_positive": float(np.mean(bootstrap > 0)),
            "replicates": len(differences),
            "bootstrap_resamples": len(bootstrap),
        }
    return report


def main() -> None:
    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for dataset_index, specification in enumerate(DATASETS, start=1):
        archive = np.load(ROOT / specification["features"])
        tensor, buses = archive["x"], archive["buses"]
        bus_index = {str(bus): index for index, bus in enumerate(buses)}
        row_lookup = {
            int(scenario): row for row, scenario in enumerate(archive["scenario_ids"])
        }
        metadata = pd.read_csv(ROOT / specification["metadata"]).merge(
            pd.read_csv(ROOT / specification["splits"]),
            on=["scenario_id", "topology_id", "is_fault", "faulted_element"],
            validate="one_to_one",
        )
        metadata["tensor_row"] = metadata["scenario_id"].map(row_lookup)
        fit = metadata.loc[
            metadata["split"].isin(["train", "validation"])
            & (metadata["operational_prefault"] == 1)
            & (metadata["is_fault"] == 1)
        ]
        test = metadata.loc[
            (metadata["split"] == "test")
            & (metadata["operational_prefault"] == 1)
            & (metadata["is_fault"] == 1)
        ]
        if set(test["topology_id"]) != {"tie7_open_l105"}:
            raise RuntimeError("Unexpected locked IEEE 123 test topology")
        base = json.loads(
            (ROOT / specification["base_placements"]).read_text(encoding="utf-8")
        )["placements"]
        zone = json.loads(
            (ROOT / specification["zone_placements"]).read_text(encoding="utf-8")
        )["placements"]
        sensors = {
            "facility_tau8": zone["zone_logdet_beta_0.00_tau_8"][BUDGET]["sensors"],
            "random": base["random"][BUDGET]["sensors"],
            "mean_degree": base["mean_degree"][BUDGET]["sensors"],
            "fisher_discriminability": base["fisher_discriminability"][BUDGET][
                "sensors"
            ],
            "submodular_alpha_0.25_tau_3": base["submodular_alpha_0.25"][BUDGET][
                "sensors"
            ],
            "zone_logdet_beta_0.10_tau_8": zone[
                "zone_logdet_beta_0.10_tau_8"
            ][BUDGET]["sensors"],
        }
        fit_rows = fit["tensor_row"].to_numpy(dtype=int)
        test_rows = test["tensor_row"].to_numpy(dtype=int)
        y_fit = fit["faulted_element"].astype(str).to_numpy()
        y_test = test["faulted_element"].astype(str).to_numpy()
        for placement, selected_buses in sensors.items():
            positions = [bus_index[bus] for bus in selected_buses]
            x_fit = tensor[fit_rows][:, positions].reshape(len(fit), -1)
            x_test = tensor[test_rows][:, positions].reshape(len(test), -1)
            for seed in MODEL_SEEDS:
                classifier = model(seed)
                classifier.fit(x_fit, y_fit)
                probability = classifier.predict_proba(x_test)
                prediction = classifier.classes_[np.argmax(probability, axis=1)]
                rows.append(
                    {
                        "simulation_seed": specification["simulation_seed"],
                        "model_seed": seed,
                        "placement": placement,
                        "budget": int(BUDGET),
                        "test_faults": len(test),
                        "accuracy": accuracy_score(y_test, prediction),
                        "balanced_accuracy": balanced_accuracy_score(
                            y_test, prediction
                        ),
                        "macro_f1": f1_score(
                            y_test, prediction, average="macro", zero_division=0
                        ),
                        "top3_accuracy": top3(
                            y_test, probability, classifier.classes_
                        ),
                    }
                )
        print(f"completed locked simulation {dataset_index}/{len(DATASETS)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    aggregate = (
        frame.groupby("placement")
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
    bootstrap = paired_bootstrap(frame)
    support = bool(
        aggregate.loc["facility_tau8", "macro_f1_mean"]
        > aggregate.loc["random", "macro_f1_mean"]
        and aggregate.loc["facility_tau8", "macro_f1_mean"]
        > aggregate.loc["mean_degree", "macro_f1_mean"]
    )
    report = {
        "protocol_id": "phase9_ieee123_locked_topology_v1",
        "one_time_locked_test_completed": True,
        "topology": "tie7_open_l105",
        "simulation_seeds": [item["simulation_seed"] for item in DATASETS],
        "model_seeds": list(MODEL_SEEDS),
        "fit_splits": ["train", "validation"],
        "elapsed_seconds": time.perf_counter() - started,
        "aggregate": aggregate.reset_index().to_dict(orient="records"),
        "paired_bootstrap_facility_minus_baseline": bootstrap,
        "support_rule_met": support,
        "post_test_retuning_allowed": False,
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(aggregate.to_string())
    print(json.dumps(bootstrap, indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
