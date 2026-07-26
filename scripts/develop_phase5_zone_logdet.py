"""Develop the scale-invariant task-LogDet placement on IEEE 123 validation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from build_phase4_placements import all_distances, topology_adjacency
from build_phase5_placements import (
    TRAIN_TOPOLOGIES,
    VALIDATION_TOPOLOGY,
    mean_nearest_hops,
)
from develop_ieee8500_scale_invariant import normalize_rows
from develop_ieee8500_task_logdet import task_kernel


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase5_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
OUTPUT = ROOT / "results" / "phase5_zone_logdet_placements.json"
BUDGET = 30
TAUS = (8.0, 30.0)
BETAS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)


def similarity_matrix(
    candidates: list[str],
    distances_by_topology: dict[str, dict[str, dict[str, int]]],
    tau: float,
) -> np.ndarray:
    matrix = np.zeros((len(candidates), len(candidates)), dtype=np.float64)
    for distances in distances_by_topology.values():
        for sensor_index, sensor in enumerate(candidates):
            matrix[sensor_index] += np.array(
                [math.exp(-distances[sensor][target] / tau) for target in candidates]
            )
    return matrix / len(distances_by_topology)


def greedy(kernel: np.ndarray, similarity: np.ndarray, beta: float) -> list[int]:
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    bound = BUDGET * math.log1p(float(np.diag(kernel).max())) + 1e-12
    while len(selected) < BUDGET:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features_path = args.features.resolve()
    metadata_path = args.metadata.resolve()
    splits_path = args.splits.resolve()
    output_path = args.output.resolve()
    archive = np.load(features_path)
    tensor = archive["x"]
    all_buses = [str(value) for value in archive["buses"]]
    candidate_positions = [index for index, bus in enumerate(all_buses) if bus != "150"]
    candidates = [all_buses[index] for index in candidate_positions]
    scenario_ids = archive["scenario_ids"]
    row_by_scenario = {int(value): index for index, value in enumerate(scenario_ids)}
    metadata = pd.read_csv(metadata_path).merge(
        pd.read_csv(splits_path),
        on=["scenario_id", "topology_id", "is_fault", "faulted_element"],
        validate="one_to_one",
    )
    train = metadata.loc[
        (metadata["split"] == "train")
        & (metadata["operational_prefault"] == 1)
        & (metadata["is_fault"] == 1)
    ]
    rows = np.array([row_by_scenario[int(value)] for value in train["scenario_id"]])
    response = np.abs(tensor[rows][..., 2]).sum(axis=2) / np.maximum(
        tensor[rows][..., 5].sum(axis=2), 1
    )
    response = normalize_rows(np.asarray(response[:, candidate_positions], dtype=np.float64))
    labels = train["faulted_element"].astype(str).to_numpy()
    kernel = task_kernel(response, labels)

    train_distances = {
        topology: all_distances(topology_adjacency(topology), candidates)
        for topology in TRAIN_TOPOLOGIES
    }
    validation_distances = {
        VALIDATION_TOPOLOGY: all_distances(
            topology_adjacency(VALIDATION_TOPOLOGY), candidates
        )
    }
    placements: dict[str, dict[str, object]] = {}
    for tau in TAUS:
        similarity = similarity_matrix(candidates, train_distances, tau)
        for beta in BETAS:
            ranking = greedy(kernel, similarity, beta)
            sensors = [candidates[index] for index in ranking]
            method = f"zone_logdet_beta_{beta:.2f}_tau_{tau:g}"
            placements[method] = {
                str(BUDGET): {
                    "sensors": sensors,
                    "train_mean_nearest_hops": mean_nearest_hops(
                        sensors, candidates, train_distances
                    ),
                    "validation_mean_nearest_hops": mean_nearest_hops(
                        sensors, candidates, validation_distances
                    ),
                }
            }
            print(f"completed {method}", flush=True)
    report = {
        "status": "development only; locked test topology not used",
        "seed": args.seed,
        "candidate_bus_count": len(candidates),
        "training_fault_scenarios": len(train),
        "feature": "L2-normalized mean absolute three-phase voltage-change signature",
        "objective": "beta * normalized class-aware logdet + (1-beta) * multi-topology facility coverage",
        "training_topologies": list(TRAIN_TOPOLOGIES),
        "validation_topology": VALIDATION_TOPOLOGY,
        "test_topology_used": False,
        "budgets": [BUDGET],
        "placements": placements,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
