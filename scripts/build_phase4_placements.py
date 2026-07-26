"""Build training-only sensor-placement rankings for phase 4."""

from __future__ import annotations

import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from opendssdirect import dss

from gridfault.scenarios import SourceStrength, TOPOLOGIES, base_bus, compile_scenario


ROOT = Path(__file__).resolve().parents[1]
MASTER = (ROOT / "data" / "external" / "ieee123" / "IEEE123Master.dss").resolve()
METADATA = ROOT / "data" / "interim" / "ieee123_phase3_metadata.csv"
MEASUREMENTS = ROOT / "data" / "interim" / "ieee123_phase3_measurements.csv.gz"
SPLITS = ROOT / "data" / "processed" / "phase3_split_manifest.csv"
OUTPUT = ROOT / "results" / "phase4_sensor_placements.json"
BUDGETS = (5, 10, 15, 20, 30)
TRAIN_TOPOLOGIES = ("base", "tie7_open_l51", "tie7_open_l45", "tie7_open_l36")
VALIDATION_TOPOLOGY = "tie7_open_l68"


def add_edge(adjacency: dict[str, set[str]], left: str, right: str) -> None:
    left = base_bus(left)
    right = base_bus(right)
    if left == right or "_open" in left or "_open" in right:
        return
    adjacency.setdefault(left, set()).add(right)
    adjacency.setdefault(right, set()).add(left)


def topology_adjacency(topology_id: str) -> dict[str, set[str]]:
    compile_scenario(
        MASTER,
        source=SourceStrength(),
        topology=TOPOLOGIES[topology_id],
        load_multiplier=1.0,
        pv_penetration=0.0,
        irradiance=0.0,
    )
    adjacency: dict[str, set[str]] = {}
    index = dss.Lines.First()
    while index:
        buses = dss.CktElement.BusNames()
        if dss.CktElement.Enabled() and len(buses) >= 2:
            add_edge(adjacency, buses[0], buses[1])
        index = dss.Lines.Next()
    index = dss.Transformers.First()
    while index:
        buses = dss.CktElement.BusNames()
        if dss.CktElement.Enabled() and len(buses) >= 2:
            for left, right in zip(buses, buses[1:], strict=False):
                add_edge(adjacency, left, right)
        index = dss.Transformers.Next()
    return adjacency


def all_distances(
    adjacency: dict[str, set[str]], candidates: list[str]
) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for source in candidates:
        distance = {source: 0}
        queue: deque[str] = deque([source])
        while queue:
            bus = queue.popleft()
            for neighbor in adjacency.get(bus, set()):
                if neighbor in candidates and neighbor not in distance:
                    distance[neighbor] = distance[bus] + 1
                    queue.append(neighbor)
        if len(distance) != len(candidates):
            missing = sorted(set(candidates) - set(distance))
            raise RuntimeError(
                f"Topology is disconnected from {source}; missing {missing[:5]}"
            )
        result[source] = distance
    return result


def mean_coverage_distance(
    sensors: list[str],
    candidates: list[str],
    distances_by_topology: dict[str, dict[str, dict[str, int]]],
) -> float:
    values = []
    for topology_distances in distances_by_topology.values():
        for target in candidates:
            values.append(min(topology_distances[sensor][target] for sensor in sensors))
    return float(np.mean(values))


def greedy_coverage_ranking(
    candidates: list[str],
    distances_by_topology: dict[str, dict[str, dict[str, int]]],
) -> list[str]:
    selected: list[str] = []
    while len(selected) < max(BUDGETS):
        choice = min(
            (bus for bus in candidates if bus not in selected),
            key=lambda bus: (
                mean_coverage_distance(selected + [bus], candidates, distances_by_topology),
                bus,
            ),
        )
        selected.append(choice)
    return selected


def normalized(values: dict[str, float]) -> dict[str, float]:
    low = min(values.values())
    high = max(values.values())
    if math.isclose(low, high):
        return {key: 0.0 for key in values}
    return {key: (value - low) / (high - low) for key, value in values.items()}


def hybrid_ranking(
    candidates: list[str],
    distances_by_topology: dict[str, dict[str, dict[str, int]]],
    sensitivity: dict[str, float],
    alpha: float = 0.5,
) -> list[str]:
    selected: list[str] = []
    sensitivity_norm = normalized({bus: sensitivity.get(bus, 0.0) for bus in candidates})
    while len(selected) < max(BUDGETS):
        remaining = [bus for bus in candidates if bus not in selected]
        coverage_raw = {
            bus: -mean_coverage_distance(
                selected + [bus], candidates, distances_by_topology
            )
            for bus in remaining
        }
        coverage_norm = normalized(coverage_raw)
        choice = max(
            remaining,
            key=lambda bus: (
                alpha * sensitivity_norm[bus] + (1.0 - alpha) * coverage_norm[bus],
                sensitivity_norm[bus],
                bus,
            ),
        )
        selected.append(choice)
    return selected


def main() -> None:
    metadata = pd.read_csv(METADATA)
    measurements = pd.read_csv(MEASUREMENTS)
    splits = pd.read_csv(SPLITS)[["scenario_id", "split"]]
    training_ids = set(splits.loc[splits["split"] == "train", "scenario_id"])
    training_fault_ids = set(
        metadata.loc[
            metadata["scenario_id"].isin(training_ids) & (metadata["is_fault"] == 1),
            "scenario_id",
        ]
    )
    training_measurements = measurements.loc[
        measurements["scenario_id"].isin(training_fault_ids)
    ].copy()
    training_measurements["bus"] = training_measurements["node"].map(base_bus)
    training_measurements["absolute_change"] = training_measurements[
        "voltage_change_pu"
    ].abs()
    sensitivity_series = training_measurements.groupby("bus")["absolute_change"].median()
    sensitivity = sensitivity_series.to_dict()

    measurement_buses = sorted({base_bus(node) for node in measurements["node"].unique()})
    candidates = [bus for bus in measurement_buses if bus != "150"]
    train_adjacencies = {
        topology_id: topology_adjacency(topology_id)
        for topology_id in TRAIN_TOPOLOGIES
    }
    train_distances = {
        topology_id: all_distances(adjacency, candidates)
        for topology_id, adjacency in train_adjacencies.items()
    }
    validation_distances = {
        VALIDATION_TOPOLOGY: all_distances(
            topology_adjacency(VALIDATION_TOPOLOGY), candidates
        )
    }

    rng = random.Random(20260713)
    random_ranking = candidates.copy()
    rng.shuffle(random_ranking)
    degree_score = {
        bus: float(
            np.mean([len(adjacency.get(bus, set())) for adjacency in train_adjacencies.values()])
        )
        for bus in candidates
    }
    rankings = {
        "random": random_ranking[: max(BUDGETS)],
        "mean_degree": sorted(candidates, key=lambda bus: (-degree_score[bus], bus))[
            : max(BUDGETS)
        ],
        "train_voltage_sensitivity": sorted(
            candidates, key=lambda bus: (-sensitivity.get(bus, 0.0), bus)
        )[: max(BUDGETS)],
        "multi_topology_coverage": greedy_coverage_ranking(candidates, train_distances),
        "hybrid_alpha_0.5": hybrid_ranking(
            candidates, train_distances, sensitivity, alpha=0.5
        ),
    }

    placements: dict[str, dict[str, object]] = {}
    for method, ranking in rankings.items():
        placements[method] = {}
        for budget in BUDGETS:
            sensors = ranking[:budget]
            placements[method][str(budget)] = {
                "sensors": sensors,
                "train_mean_nearest_hops": mean_coverage_distance(
                    sensors, candidates, train_distances
                ),
                "validation_mean_nearest_hops": mean_coverage_distance(
                    sensors, candidates, validation_distances
                ),
                "mean_training_sensitivity": float(
                    np.mean([sensitivity.get(bus, 0.0) for bus in sensors])
                ),
            }

    report = {
        "seed": 20260713,
        "candidate_bus_count": len(candidates),
        "budgets": list(BUDGETS),
        "training_topologies": list(TRAIN_TOPOLOGIES),
        "validation_topology": VALIDATION_TOPOLOGY,
        "test_topology_used": False,
        "sensitivity_fit": "training fault scenarios only; median absolute voltage change",
        "hybrid_objective": "0.5 normalized training sensitivity + 0.5 normalized greedy multi-topology coverage",
        "placements": placements,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for method in placements:
        row = placements[method]["30"]
        print(
            f"{method}: train_hops={row['train_mean_nearest_hops']:.3f}, "
            f"val_hops={row['validation_mean_nearest_hops']:.3f}, "
            f"sensitivity={row['mean_training_sensitivity']:.5f}"
        )
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

