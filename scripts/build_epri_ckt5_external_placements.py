"""Build preregistered Circuit 5 placements using training data only."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from opendssdirect import dss

from build_ieee8500_placements import distance_matrix
from develop_ieee8500_hierarchical import topology_zones
from develop_ieee8500_scale_invariant import normalize_rows
from develop_ieee8500_task_logdet import task_kernel
from generate_epri_ckt5_dataset import OUTPUT_PREFIX, primary_candidates


ROOT = Path(__file__).resolve().parents[1]
FEATURES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_features.npy")
METADATA = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_metadata.csv")
BUSES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_buses.json")
OUTPUT = ROOT / "results" / "epri_ckt5_external_placements.json"
ZONE_MAP = ROOT / "results" / "epri_ckt5_topology_zones.json"
BETA = 0.10
TAU = 30.0
LINES_PER_ZONE = 10
RANDOM_REPEATS = 50
SEED = 20260716


def adjacency(buses: list[str]) -> tuple[dict[str, set[str]], list[object]]:
    candidates, generated_buses = primary_candidates()
    if generated_buses != buses:
        raise RuntimeError("Circuit 5 candidate-bus order changed")
    graph = {bus: set() for bus in buses}
    for candidate in candidates:
        dss.Lines.Name(candidate.line)
        endpoints = [value.lower().split(".")[0] for value in dss.CktElement.BusNames()]
        if len(endpoints) >= 2 and endpoints[0] in graph and endpoints[1] in graph:
            graph[endpoints[0]].add(endpoints[1])
            graph[endpoints[1]].add(endpoints[0])
    return graph, candidates


def greedy(
    kernel: np.ndarray, similarity: np.ndarray, beta: float, budget: int
) -> list[int]:
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    bound = budget * math.log1p(float(np.diag(kernel).max())) + 1e-12
    while len(selected) < budget:
        if selected:
            chosen = kernel[np.ix_(selected, selected)]
            inverse = np.linalg.pinv(np.eye(len(selected)) + chosen)
            cross = kernel[:, selected]
            conditional = np.diag(kernel) - np.einsum(
                "ij,jk,ik->i", cross, inverse, cross
            )
        else:
            conditional = np.diag(kernel).copy()
        logdet_gain = np.log1p(np.maximum(conditional, 0.0)) / bound
        gains = np.full(len(kernel), -np.inf)
        for candidate in range(len(kernel)):
            if candidate in selected:
                continue
            coverage_gain = float(
                np.mean(np.maximum(covered, similarity[candidate]) - covered)
            )
            gains[candidate] = (
                beta * logdet_gain[candidate]
                + (1.0 - beta) * coverage_gain
            )
        selected.append(int(np.argmax(gains)))
        covered = np.maximum(covered, similarity[selected[-1]])
    return selected


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    metadata = pd.read_csv(METADATA)
    features = np.load(FEATURES, mmap_mode="r")
    graph, candidates = adjacency(buses)
    distances = distance_matrix(graph, buses)
    zone_count = math.ceil(len(candidates) / LINES_PER_ZONE)
    anchors, assignment = topology_zones(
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
    train_features = features[train_rows]
    train_response = np.abs(train_features[..., 2]).sum(axis=2) / np.maximum(
        train_features[..., 5].sum(axis=2), 1
    )
    train_response = normalize_rows(np.asarray(train_response, dtype=np.float64))
    kernel = task_kernel(train_response, train["zone_label"].astype(str).to_numpy())
    similarity = np.where(
        distances < len(buses), np.exp(-distances / TAU), 0.0
    )
    primary_budget = math.ceil(0.10 * len(buses))
    secondary_budget = math.ceil(0.05 * len(buses))
    max_budget = primary_budget
    frozen_ranking = greedy(kernel, similarity, BETA, max_budget)
    facility_ranking = greedy(kernel, similarity, 0.0, max_budget)
    degree_ranking = list(
        np.argsort(-np.array([len(graph[bus]) for bus in buses]), kind="stable")[
            :max_budget
        ]
    )
    rankings: dict[str, list[int]] = {
        "frozen_zone_logdet_beta_0.10_tau_30": frozen_ranking,
        "facility_coverage_tau_30": facility_ranking,
        "degree_ranking": degree_ranking,
    }
    for repeat in range(RANDOM_REPEATS):
        indices = list(range(len(buses)))
        random.Random(SEED + repeat).shuffle(indices)
        rankings[f"random_{repeat:02d}"] = indices[:max_budget]

    placements: dict[str, dict[str, object]] = {}
    for method, ranking in rankings.items():
        placements[method] = {}
        for budget in (secondary_budget, primary_budget):
            selected = ranking[:budget]
            nearest = distances[selected].min(axis=0)
            placements[method][str(budget)] = {
                "sensors": [buses[index] for index in selected],
                "mean_nearest_hops": float(nearest.mean()),
                "uncovered_buses": int(np.sum(nearest >= len(buses))),
            }
    report = {
        "protocol_id": "phase7_epri_ckt5_external_v1",
        "placement_data": "training fault split only",
        "validation_or_test_used": False,
        "candidate_buses": len(buses),
        "faulted_lines": len(candidates),
        "zones": zone_count,
        "primary_budget": primary_budget,
        "secondary_budget": secondary_budget,
        "frozen_beta": BETA,
        "frozen_tau_hops": TAU,
        "placements": placements,
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    counts = pd.Series(line_to_zone).value_counts().sort_index()
    zones = {
        "construction": "topology-only farthest-point graph Voronoi",
        "anchors": anchors,
        "line_to_zone": line_to_zone,
        "zone_line_counts": {str(key): int(value) for key, value in counts.items()},
        "zone_count": zone_count,
        "minimum_lines_per_zone": int(counts.min()),
        "median_lines_per_zone": float(counts.median()),
        "maximum_lines_per_zone": int(counts.max()),
    }
    ZONE_MAP.write_text(json.dumps(zones, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "placements"}, indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {ZONE_MAP}")


if __name__ == "__main__":
    main()
