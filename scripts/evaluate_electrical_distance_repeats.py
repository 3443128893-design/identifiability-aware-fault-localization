"""Compare hop and electrical facility placement on development topologies.

The electrical kernel scale and tau=2 were selected on the first development
validation set.  The same placements are then evaluated on three independently
generated development datasets and five model seeds.  The locked topology is
never read by this script.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from train_phase5_baselines import top_k_accuracy


ROOT = Path(__file__).resolve().parents[1]
PLACEMENTS = ROOT / "results" / "phase10_electrical_distance_placements.json"
OUTPUT = ROOT / "results" / "phase10_electrical_distance_repeats.csv"
SUMMARY = ROOT / "results" / "phase10_electrical_distance_repeats_summary.json"
METHODS = ("hop_facility_tau_8", "electrical_facility_tau_2")
MODEL_SEEDS = (20260713, 20260714, 20260715, 20260716, 20260717)
DATASETS = (
    (
        20260713,
        "data/processed/phase5_dense_features.npz",
        "data/interim/ieee123_phase5_metadata.csv",
        "data/processed/phase5_split_manifest.csv",
    ),
    (
        20260714,
        "data/processed/phase5_seed2_dense_features.npz",
        "data/interim/ieee123_phase5_seed2_metadata.csv",
        "data/processed/phase5_seed2_split_manifest.csv",
    ),
    (
        20260715,
        "data/processed/phase5_seed3_dense_features.npz",
        "data/interim/ieee123_phase5_seed3_metadata.csv",
        "data/processed/phase5_seed3_split_manifest.csv",
    ),
)


def model(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )


def main() -> None:
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for simulation_seed, feature_path, metadata_path, split_path in DATASETS:
        archive = np.load(ROOT / feature_path)
        tensor, buses = archive["x"], archive["buses"]
        bus_index = {str(bus): index for index, bus in enumerate(buses)}
        row_lookup = {
            int(scenario): row for row, scenario in enumerate(archive["scenario_ids"])
        }
        metadata = pd.read_csv(ROOT / metadata_path).merge(
            pd.read_csv(ROOT / split_path),
            on=["scenario_id", "topology_id", "is_fault", "faulted_element"],
            validate="one_to_one",
        )
        metadata["tensor_row"] = metadata["scenario_id"].map(row_lookup)
        train = metadata.loc[
            (metadata["split"] == "train")
            & (metadata["operational_prefault"] == 1)
            & (metadata["is_fault"] == 1)
        ]
        validation = metadata.loc[
            (metadata["split"] == "validation")
            & (metadata["operational_prefault"] == 1)
            & (metadata["is_fault"] == 1)
        ]
        if set(validation["topology_id"]) != {"tie7_open_l68"}:
            raise RuntimeError("Unexpected development validation topology")
        train_rows = train["tensor_row"].to_numpy(dtype=int)
        validation_rows = validation["tensor_row"].to_numpy(dtype=int)
        y_train = train["faulted_element"].astype(str).to_numpy()
        y_validation = validation["faulted_element"].astype(str).to_numpy()
        for method in METHODS:
            sensors = placements[method]["30"]["sensors"]
            positions = [bus_index[bus] for bus in sensors]
            x_train = tensor[train_rows][:, positions].reshape(len(train), -1)
            x_validation = tensor[validation_rows][:, positions].reshape(
                len(validation), -1
            )
            for model_seed in MODEL_SEEDS:
                classifier = model(model_seed)
                classifier.fit(x_train, y_train)
                probability = classifier.predict_proba(x_validation)
                prediction = classifier.classes_[np.argmax(probability, axis=1)]
                rows.append(
                    {
                        "simulation_seed": simulation_seed,
                        "model_seed": model_seed,
                        "placement": method,
                        "accuracy": accuracy_score(y_validation, prediction),
                        "balanced_accuracy": balanced_accuracy_score(
                            y_validation, prediction
                        ),
                        "macro_f1": f1_score(
                            y_validation,
                            prediction,
                            average="macro",
                            zero_division=0,
                        ),
                        "top3_accuracy": top_k_accuracy(
                            y_validation, probability, classifier.classes_, 3
                        ),
                    }
                )
        print(f"completed simulation seed {simulation_seed}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    aggregate = (
        frame.groupby("placement")
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            accuracy_mean=("accuracy", "mean"),
            top3_mean=("top3_accuracy", "mean"),
        )
        .reset_index()
    )
    pivot = frame.pivot_table(
        index=["simulation_seed", "model_seed"],
        columns="placement",
        values="macro_f1",
    )
    differences = (
        pivot["electrical_facility_tau_2"] - pivot["hop_facility_tau_8"]
    ).to_numpy()
    rng = np.random.default_rng(20260720)
    bootstrap = np.array(
        [
            differences[rng.integers(0, len(differences), len(differences))].mean()
            for _ in range(10_000)
        ]
    )
    report = {
        "analysis_role": "post-hoc development engineering ablation",
        "locked_test_used": False,
        "selected_electrical_tau": 2.0,
        "selection_rule": "highest first-dataset validation Macro-F1 over tau in {1,2,3,5,8}",
        "replicates": len(differences),
        "aggregate": aggregate.to_dict(orient="records"),
        "electrical_minus_hop_macro_f1": {
            "mean": float(differences.mean()),
            "paired_bootstrap_95ci": [
                float(np.quantile(bootstrap, 0.025)),
                float(np.quantile(bootstrap, 0.975)),
            ],
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(aggregate.to_string(index=False))
    print(json.dumps(report["electrical_minus_hop_macro_f1"], indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
