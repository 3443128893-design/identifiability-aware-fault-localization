"""Build training-only sensor placements for IEEE 8500 external validation."""

from __future__ import annotations

import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from opendssdirect import dss
from sklearn.feature_selection import mutual_info_classif

from generate_ieee8500_dataset import OUTPUT_PREFIX, primary_candidates


ROOT = Path(__file__).resolve().parents[1]
FEATURES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_features.npy")
METADATA = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_metadata.csv")
BUSES = OUTPUT_PREFIX.with_name(OUTPUT_PREFIX.name + "_buses.json")
OUTPUT = ROOT / "results" / "ieee8500_sensor_placements.json"
BUDGETS = (15, 30, 50)
MAX_BUDGET = max(BUDGETS)
ALPHA = 0.25
TAU_HOPS = 8.0
SEED = 20260713


def adjacency(candidates: list[str]) -> dict[str, set[str]]:
    lines, generated_buses = primary_candidates()
    if generated_buses != candidates:
        raise RuntimeError("IEEE 8500 candidate-bus order changed")
    graph = {bus: set() for bus in candidates}
    for candidate in lines:
        dss.Lines.Name(candidate.line)
        endpoints = [bus.lower().split(".")[0] for bus in dss.CktElement.BusNames()]
        if len(endpoints) >= 2 and endpoints[0] in graph and endpoints[1] in graph:
            graph[endpoints[0]].add(endpoints[1])
            graph[endpoints[1]].add(endpoints[0])
    return graph


def distance_matrix(graph: dict[str, set[str]], candidates: list[str]) -> np.ndarray:
    index = {bus: position for position, bus in enumerate(candidates)}
    unreachable = len(candidates)
    distances = np.full((len(candidates), len(candidates)), unreachable, dtype=np.int16)
    for source_index, source in enumerate(candidates):
        distances[source_index, source_index] = 0
        queue: deque[str] = deque([source])
        while queue:
            current = queue.popleft()
            current_distance = int(distances[source_index, index[current]])
            for neighbor in graph[current]:
                neighbor_index = index[neighbor]
                if distances[source_index, neighbor_index] == unreachable:
                    distances[source_index, neighbor_index] = current_distance + 1
                    queue.append(neighbor)
    return distances


def normalized(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if math.isclose(low, high):
        return np.zeros_like(values)
    return (values - low) / (high - low)


def fisher_scores(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    means, variances = [], []
    for label in np.unique(labels):
        group = x[labels == label]
        means.append(group.mean(axis=0))
        variances.append(group.var(axis=0))
    between = np.var(np.stack(means), axis=0)
    within = np.mean(np.stack(variances), axis=0)
    return between / (within + 1e-10)


def greedy_joint(similarity: np.ndarray, discriminability: np.ndarray) -> list[int]:
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    d_norm = normalized(discriminability)
    while len(selected) < MAX_BUDGET:
        best, best_gain = -1, -math.inf
        for candidate in range(similarity.shape[0]):
            if candidate in selected:
                continue
            coverage_gain = float(
                np.mean(np.maximum(covered, similarity[candidate]) - covered)
            )
            gain = (1.0 - ALPHA) * coverage_gain + ALPHA * d_norm[candidate] / MAX_BUDGET
            if gain > best_gain:
                best, best_gain = candidate, gain
        selected.append(best)
        covered = np.maximum(covered, similarity[best])
    return selected


def greedy_facility(similarity: np.ndarray) -> list[int]:
    return greedy_joint(similarity, np.zeros(similarity.shape[0]))


def d_optimal(covariance: np.ndarray) -> list[int]:
    selected: list[int] = []
    while len(selected) < MAX_BUDGET:
        if not selected:
            gains = np.diag(covariance).copy()
        else:
            chosen = covariance[np.ix_(selected, selected)]
            inverse = np.linalg.pinv(chosen + 1e-6 * np.eye(len(selected)))
            cross = covariance[:, selected]
            gains = np.diag(covariance) - np.einsum(
                "ij,jk,ik->i", cross, inverse, cross
            )
        gains[selected] = -np.inf
        selected.append(int(np.argmax(gains)))
    return selected


def main() -> None:
    candidates = json.loads(BUSES.read_text(encoding="utf-8"))
    metadata = pd.read_csv(METADATA)
    features = np.load(FEATURES, mmap_mode="r")
    train_fault = metadata.loc[
        (metadata["split"] == "train") & (metadata["is_fault"] == 1)
    ]
    rows = train_fault["scenario_id"].to_numpy(dtype=int)
    response = np.abs(features[rows, ..., 2])
    availability = features[rows, ..., 5]
    x = (response.sum(axis=2) / np.maximum(availability.sum(axis=2), 1)).astype(
        np.float64
    )
    labels = train_fault["faulted_element"].to_numpy()
    fisher = fisher_scores(x, labels)
    mutual_information = mutual_info_classif(
        x, labels, n_neighbors=3, random_state=SEED
    )
    graph = adjacency(candidates)
    distances = distance_matrix(graph, candidates)
    similarity = np.where(
        distances < len(candidates), np.exp(-distances / TAU_HOPS), 0.0
    )
    degree = np.array([len(graph[bus]) for bus in candidates], dtype=float)
    rng = random.Random(SEED)
    random_indices = list(range(len(candidates)))
    rng.shuffle(random_indices)
    rankings = {
        "random": random_indices[:MAX_BUDGET],
        "mean_degree": list(np.argsort(-degree, kind="stable")[:MAX_BUDGET]),
        "fisher_discriminability": list(
            np.argsort(-fisher, kind="stable")[:MAX_BUDGET]
        ),
        "mutual_information": list(
            np.argsort(-mutual_information, kind="stable")[:MAX_BUDGET]
        ),
        "d_optimal": d_optimal(np.cov(x, rowvar=False)),
        "facility_coverage": greedy_facility(similarity),
        "submodular_alpha_0.25": greedy_joint(similarity, fisher),
    }
    placements: dict[str, dict[str, object]] = {}
    for method, ranking in rankings.items():
        placements[method] = {}
        for budget in BUDGETS:
            selected = ranking[:budget]
            nearest = distances[selected].min(axis=0)
            placements[method][str(budget)] = {
                "sensors": [candidates[index] for index in selected],
                "mean_nearest_hops": float(nearest.mean()),
                "uncovered_candidate_buses": int(
                    np.sum(nearest >= len(candidates))
                ),
                "mean_training_fisher": float(fisher[selected].mean()),
                "mean_training_mutual_information": float(
                    mutual_information[selected].mean()
                ),
            }
    report = {
        "dataset_version": "ieee8500_external_v1",
        "candidate_bus_count": len(candidates),
        "faulted_line_classes": int(train_fault["faulted_element"].nunique()),
        "training_fault_scenarios": len(train_fault),
        "budgets": list(BUDGETS),
        "alpha_transferred_from_ieee123_validation": ALPHA,
        "tau_hops": TAU_HOPS,
        "external_validation_or_test_used_for_placement": False,
        "placements": placements,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for method in placements:
        print(method, placements[method]["30"])
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
