"""Diagnose fixed graph-propagation features with a random forest."""

from __future__ import annotations

import csv
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from train_graph_filter_mlp import (
    FEATURES,
    METADATA,
    OUTPUT,
    PLACEMENTS,
    RUNS,
    SPLITS,
    graph_filtered_features,
    normalized_adjacency,
    top_k_accuracy,
)


FOREST_OUTPUT = OUTPUT.with_name("phase4_graph_filter_forest.csv")
FOREST_SUMMARY = OUTPUT.with_name("phase4_graph_filter_forest_summary.json")


def main() -> None:
    archive = np.load(FEATURES)
    scenario_ids = archive["scenario_ids"]
    buses = archive["buses"]
    tensor = archive["x"]
    row_by_id = {int(value): index for index, value in enumerate(scenario_ids)}
    metadata = pd.read_csv(METADATA).merge(
        pd.read_csv(SPLITS)[["scenario_id", "split"]], on="scenario_id"
    )
    metadata["tensor_row"] = metadata["scenario_id"].map(row_by_id)
    training = metadata.loc[(metadata["split"] == "train") & (metadata["is_fault"] == 1)]
    validation = metadata.loc[
        (metadata["split"] == "validation") & (metadata["is_fault"] == 1)
    ]
    active = pd.concat([training, validation], ignore_index=True)
    rows = active["tensor_row"].to_numpy(dtype=int)
    topology_ids = active["topology_id"].to_numpy(dtype=str)
    matrices = {
        topology_id: normalized_adjacency(topology_id, buses)
        for topology_id in sorted(set(topology_ids))
    }
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    training_count = len(training)

    results: list[dict[str, object]] = []
    for method, budgets in RUNS.items():
        for budget in budgets:
            sensors = placements[method][str(budget)]["sensors"]
            x = graph_filtered_features(
                tensor[rows], buses, topology_ids, sensors, matrices
            )
            model = RandomForestClassifier(
                n_estimators=400,
                class_weight="balanced_subsample",
                max_features="sqrt",
                n_jobs=-1,
                random_state=20260713,
            )
            started = time.perf_counter()
            model.fit(x[:training_count], training["faulted_element"].to_numpy())
            prediction = model.predict(x[training_count:])
            probabilities = model.predict_proba(x[training_count:])
            results.append(
                {
                    "placement": method,
                    "budget": budget,
                    "accuracy": accuracy_score(
                        validation["faulted_element"], prediction
                    ),
                    "macro_f1": f1_score(
                        validation["faulted_element"],
                        prediction,
                        average="macro",
                        zero_division=0,
                    ),
                    "top3_accuracy": top_k_accuracy(
                        validation["faulted_element"].to_numpy(),
                        probabilities,
                        model.classes_,
                    ),
                    "fit_predict_seconds": time.perf_counter() - started,
                }
            )
            print(results[-1])

    with FOREST_OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    ordered = sorted(results, key=lambda row: float(row["macro_f1"]), reverse=True)
    FOREST_SUMMARY.write_text(
        json.dumps(
            {
                "model": "two fixed normalized-adjacency propagation steps + random forest",
                "is_trainable_gnn": False,
                "selection_split": "validation topology only",
                "test_split_evaluated": False,
                "results": ordered,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {FOREST_OUTPUT}")
    print(f"Wrote {FOREST_SUMMARY}")


if __name__ == "__main__":
    main()

