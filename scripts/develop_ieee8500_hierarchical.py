"""Develop topology-defined protection-zone localization on IEEE 8500.

IEEE 8500 has already been reclassified as a development feeder.  Zones are
constructed from topology alone, before inspecting measurement outcomes.  The
script therefore tests whether a label-aware submodular placement is useful at
an operationally meaningful resolution without silently redefining zones from
classification errors.
"""

from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from build_ieee8500_placements import (
    BUSES,
    FEATURES,
    METADATA,
    adjacency,
    distance_matrix,
)
from develop_ieee8500_scale_invariant import normalize_rows
from develop_ieee8500_task_logdet import task_kernel
from generate_ieee8500_dataset import primary_candidates


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "ieee8500_hierarchical_development.csv"
PLACEMENTS = ROOT / "results" / "ieee8500_hierarchical_placements.json"
ZONE_MAP = ROOT / "results" / "ieee8500_topology_zones.json"
LINES_PER_ZONE = 10
BUDGETS = (30, 60)
MAX_BUDGET = max(BUDGETS)
TAUS = (8.0, 30.0)
BETAS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)


def connected_components(graph: dict[str, set[str]]) -> list[list[str]]:
    remaining = set(graph)
    components: list[list[str]] = []
    while remaining:
        start = min(remaining)
        queue: deque[str] = deque([start])
        component: list[str] = []
        remaining.remove(start)
        while queue:
            current = queue.popleft()
            component.append(current)
            for neighbor in sorted(graph[current]):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
        components.append(sorted(component))
    return sorted(components, key=lambda values: (-len(values), values[0]))


def topology_zones(
    buses: list[str],
    graph: dict[str, set[str]],
    distances: np.ndarray,
    fault_buses: list[str],
    zone_count: int,
) -> tuple[list[str], dict[str, int]]:
    """Create deterministic graph Voronoi zones by farthest-point anchors."""

    index = {bus: position for position, bus in enumerate(buses)}
    eligible = sorted(set(fault_buses))
    eligible_set = set(eligible)
    anchors: list[str] = []

    # Seed every component containing a faulted line, then spread remaining
    # anchors by maximum distance.  Lexical tie-breaking makes the map stable.
    for component in connected_components(graph):
        candidates = sorted(eligible_set.intersection(component))
        if candidates:
            anchors.append(
                min(candidates, key=lambda bus: (-len(graph[bus]), bus))
            )
    if len(anchors) > zone_count:
        raise RuntimeError("Requested fewer zones than fault-bearing components")

    while len(anchors) < zone_count:
        anchor_indices = [index[bus] for bus in anchors]
        best_bus = None
        best_distance = -1
        for bus in eligible:
            if bus in anchors:
                continue
            nearest = int(distances[index[bus], anchor_indices].min())
            if nearest > best_distance:
                best_bus, best_distance = bus, nearest
        if best_bus is None:
            raise RuntimeError("Unable to select the requested number of zones")
        anchors.append(best_bus)

    anchor_indices = np.array([index[bus] for bus in anchors], dtype=int)
    assignment: dict[str, int] = {}
    for bus in buses:
        values = distances[index[bus], anchor_indices]
        assignment[bus] = int(np.argmin(values))
    return anchors, assignment


def greedy_logdet_coverage(
    kernel: np.ndarray,
    similarity: np.ndarray,
    beta: float,
) -> list[int]:
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    bound = MAX_BUDGET * math.log1p(float(np.diag(kernel).max())) + 1e-12
    while len(selected) < MAX_BUDGET:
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
        best = int(np.argmax(gains))
        selected.append(best)
        covered = np.maximum(covered, similarity[best])
    return selected


def prototype_metrics(
    x: np.ndarray,
    metadata: pd.DataFrame,
    selected: list[int],
    split: str,
    label_column: str,
    top_k: int,
) -> dict[str, float]:
    train = metadata.loc[(metadata["split"] == "train") & (metadata["is_fault"] == 1)]
    evaluation = metadata.loc[
        (metadata["split"] == split) & (metadata["is_fault"] == 1)
    ]
    train_x = normalize_rows(x[train["scenario_id"].to_numpy(dtype=int)][:, selected])
    evaluation_x = normalize_rows(
        x[evaluation["scenario_id"].to_numpy(dtype=int)][:, selected]
    )
    train_labels = train[label_column].astype(str).to_numpy()
    truth = evaluation[label_column].astype(str).to_numpy()
    classes = np.array(sorted(np.unique(train_labels)))
    centroids = normalize_rows(
        np.stack([train_x[train_labels == label].mean(axis=0) for label in classes])
    )
    scores = evaluation_x @ centroids.T
    order = np.argsort(-scores, axis=1)
    prediction = classes[order[:, 0]]
    width = min(top_k, len(classes))
    top = float(
        np.mean(np.any(classes[order[:, :width]] == truth[:, None], axis=1))
    )
    return {
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, average="macro", zero_division=0),
        f"top{top_k}_accuracy": top,
    }


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    metadata = pd.read_csv(METADATA)
    features = np.load(FEATURES, mmap_mode="r")
    response = np.abs(features[..., 2]).sum(axis=2) / np.maximum(
        features[..., 5].sum(axis=2), 1
    )
    response = normalize_rows(np.asarray(response, dtype=np.float64))

    line_candidates, generated_buses = primary_candidates()
    if generated_buses != buses:
        raise RuntimeError("IEEE 8500 candidate-bus order changed")
    graph = adjacency(buses)
    distances = distance_matrix(graph, buses)
    zone_count = math.ceil(len(line_candidates) / LINES_PER_ZONE)
    anchors, assignment = topology_zones(
        buses,
        graph,
        distances,
        [candidate.bus for candidate in line_candidates],
        zone_count,
    )
    line_to_zone = {
        candidate.line: assignment[candidate.bus] for candidate in line_candidates
    }
    fault_mask = metadata["is_fault"] == 1
    metadata.loc[fault_mask, "zone_label"] = metadata.loc[
        fault_mask, "faulted_element"
    ].map(line_to_zone)
    if metadata.loc[fault_mask, "zone_label"].isna().any():
        raise RuntimeError("At least one faulted line was not assigned to a zone")
    metadata["zone_label"] = metadata["zone_label"].fillna(-1).astype(int)

    train = metadata.loc[(metadata["split"] == "train") & fault_mask]
    train_rows = train["scenario_id"].to_numpy(dtype=int)
    zone_labels = train["zone_label"].astype(str).to_numpy()
    kernel = task_kernel(response[train_rows], zone_labels)

    rows: list[dict[str, object]] = []
    placement_report: dict[str, object] = {}
    for tau in TAUS:
        similarity = np.where(
            distances < len(buses), np.exp(-distances / tau), 0.0
        )
        for beta in BETAS:
            ranking = greedy_logdet_coverage(kernel, similarity, beta)
            method = f"zone_logdet_beta_{beta:.2f}_tau_{tau:g}"
            placement_report[method] = {}
            for budget in BUDGETS:
                selected = ranking[:budget]
                nearest = distances[selected].min(axis=0)
                placement_report[method][str(budget)] = {
                    "sensors": [buses[index] for index in selected],
                    "mean_nearest_hops": float(nearest.mean()),
                    "uncovered_buses": int(np.sum(nearest >= len(buses))),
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
                            "beta": beta,
                            "tau_hops": tau,
                            "budget": budget,
                            "split": split,
                            "zone_accuracy": zone["accuracy"],
                            "zone_macro_f1": zone["macro_f1"],
                            "zone_top3_accuracy": zone["top3_accuracy"],
                            "exact_line_accuracy": exact["accuracy"],
                            "exact_line_macro_f1": exact["macro_f1"],
                            "exact_line_top10_accuracy": exact["top10_accuracy"],
                        }
                    )
            print(f"completed {method}", flush=True)

    zone_sizes = pd.Series(line_to_zone).value_counts().sort_index()
    zone_report = {
        "construction": "topology-only farthest-point graph Voronoi",
        "lines_per_zone_target": LINES_PER_ZONE,
        "zone_count": zone_count,
        "connected_components": len(connected_components(graph)),
        "anchors": anchors,
        "line_to_zone": line_to_zone,
        "zone_line_counts": {str(key): int(value) for key, value in zone_sizes.items()},
        "minimum_lines_per_zone": int(zone_sizes.min()),
        "median_lines_per_zone": float(zone_sizes.median()),
        "maximum_lines_per_zone": int(zone_sizes.max()),
    }
    ZONE_MAP.write_text(json.dumps(zone_report, indent=2), encoding="utf-8")
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    report = {
        "status": "post-failure development; not external confirmation",
        "feature": "L2-normalized mean absolute three-phase voltage-change signature",
        "classifier": "cosine nearest class prototype",
        "primary_task": f"topology-defined {zone_count}-zone localization",
        "secondary_task": f"exact {len(line_candidates)}-line localization",
        "objective": "beta * normalized zone-aware logdet + (1-beta) * facility coverage",
        "budgets": list(BUDGETS),
        "placements": placement_report,
    }
    PLACEMENTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = (
        frame.groupby(["placement", "beta", "tau_hops", "budget"])[
            [
                "zone_accuracy",
                "zone_macro_f1",
                "zone_top3_accuracy",
                "exact_line_top10_accuracy",
            ]
        ]
        .mean()
        .sort_values("zone_macro_f1", ascending=False)
    )
    print(summary.head(20).to_string())
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {PLACEMENTS}")
    print(f"Wrote {ZONE_MAP}")


if __name__ == "__main__":
    main()
