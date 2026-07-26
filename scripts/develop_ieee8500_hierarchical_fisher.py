"""Develop zone-level Fisher plus coverage placement on IEEE 8500."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from build_ieee8500_placements import (
    BUSES,
    FEATURES,
    METADATA,
    adjacency,
    distance_matrix,
    fisher_scores,
)
from develop_ieee8500_hierarchical import (
    BUDGETS,
    LINES_PER_ZONE,
    prototype_metrics,
    topology_zones,
)
from develop_ieee8500_scale_invariant import normalize_rows
from generate_ieee8500_dataset import primary_candidates


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "ieee8500_hierarchical_fisher_development.csv"
PLACEMENTS = ROOT / "results" / "ieee8500_hierarchical_fisher_placements.json"
TAUS = (8.0, 30.0)
ALPHAS = (0.0, 0.02, 0.05, 0.10, 0.25, 0.50)
MAX_BUDGET = max(BUDGETS)


def normalized(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if math.isclose(low, high):
        return np.zeros_like(values)
    return (values - low) / (high - low)


def greedy(
    similarity: np.ndarray, discriminability: np.ndarray, alpha: float
) -> list[int]:
    scores = normalized(discriminability)
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    while len(selected) < MAX_BUDGET:
        gains = np.full(len(scores), -np.inf)
        for candidate in range(len(scores)):
            if candidate in selected:
                continue
            coverage_gain = float(
                np.mean(np.maximum(covered, similarity[candidate]) - covered)
            )
            gains[candidate] = (
                (1.0 - alpha) * coverage_gain
                + alpha * scores[candidate] / MAX_BUDGET
            )
        selected.append(int(np.argmax(gains)))
        covered = np.maximum(covered, similarity[selected[-1]])
    return selected


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    metadata = pd.read_csv(METADATA)
    features = np.load(FEATURES, mmap_mode="r")
    response = np.abs(features[..., 2]).sum(axis=2) / np.maximum(
        features[..., 5].sum(axis=2), 1
    )
    response = normalize_rows(np.asarray(response, dtype=np.float64))
    candidates, generated_buses = primary_candidates()
    if generated_buses != buses:
        raise RuntimeError("IEEE 8500 candidate-bus order changed")
    graph = adjacency(buses)
    distances = distance_matrix(graph, buses)
    zone_count = math.ceil(len(candidates) / LINES_PER_ZONE)
    _, assignment = topology_zones(
        buses,
        graph,
        distances,
        [candidate.bus for candidate in candidates],
        zone_count,
    )
    line_to_zone = {candidate.line: assignment[candidate.bus] for candidate in candidates}
    fault = metadata["is_fault"] == 1
    metadata.loc[fault, "zone_label"] = metadata.loc[
        fault, "faulted_element"
    ].map(line_to_zone)
    metadata["zone_label"] = metadata["zone_label"].fillna(-1).astype(int)
    train = metadata.loc[(metadata["split"] == "train") & fault]
    train_rows = train["scenario_id"].to_numpy(dtype=int)
    discriminability = fisher_scores(
        response[train_rows], train["zone_label"].astype(str).to_numpy()
    )

    rows: list[dict[str, object]] = []
    report_placements: dict[str, object] = {}
    for tau in TAUS:
        similarity = np.where(
            distances < len(buses), np.exp(-distances / tau), 0.0
        )
        for alpha in ALPHAS:
            ranking = greedy(similarity, discriminability, alpha)
            method = f"zone_fisher_alpha_{alpha:.2f}_tau_{tau:g}"
            report_placements[method] = {}
            for budget in BUDGETS:
                selected = ranking[:budget]
                nearest = distances[selected].min(axis=0)
                report_placements[method][str(budget)] = {
                    "sensors": [buses[index] for index in selected],
                    "mean_nearest_hops": float(nearest.mean()),
                    "mean_zone_fisher": float(discriminability[selected].mean()),
                }
                for split in ("validation", "test"):
                    zone = prototype_metrics(
                        response, metadata, selected, split, "zone_label", 3
                    )
                    exact = prototype_metrics(
                        response, metadata, selected, split, "faulted_element", 10
                    )
                    rows.append(
                        {
                            "placement": method,
                            "alpha": alpha,
                            "tau_hops": tau,
                            "budget": budget,
                            "split": split,
                            "zone_accuracy": zone["accuracy"],
                            "zone_macro_f1": zone["macro_f1"],
                            "zone_top3_accuracy": zone["top3_accuracy"],
                            "exact_line_top10_accuracy": exact["top10_accuracy"],
                        }
                    )
            print(f"completed {method}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    report = {
        "status": "post-failure development; not external confirmation",
        "feature": "L2-normalized mean absolute three-phase voltage-change signature",
        "objective": "alpha * normalized zone Fisher / max_budget + (1-alpha) * facility coverage",
        "budgets": list(BUDGETS),
        "placements": report_placements,
    }
    PLACEMENTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = (
        frame.groupby(["placement", "alpha", "tau_hops", "budget"])[
            ["zone_accuracy", "zone_macro_f1", "zone_top3_accuracy"]
        ]
        .mean()
        .sort_values("zone_macro_f1", ascending=False)
    )
    print(summary.head(20).to_string())
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {PLACEMENTS}")


if __name__ == "__main__":
    main()
