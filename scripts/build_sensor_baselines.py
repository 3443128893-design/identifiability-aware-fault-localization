"""Build deterministic random, degree, and voltage-sensitivity sensor baselines."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from opendssdirect import dss


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "external" / "ieee123" / "IEEE123Master.dss"
DEFAULT_METADATA = ROOT / "data" / "interim" / "ieee123_pilot_metadata.csv"
DEFAULT_MEASUREMENTS = (
    ROOT / "data" / "interim" / "ieee123_pilot_measurements.csv.gz"
)
DEFAULT_OUTPUT = ROOT / "results" / "sensor_placements_baseline.json"
SOURCE_BUSES = {"150", "source", "sourcebus"}


def base_bus(bus_spec: str) -> str:
    return bus_spec.lower().split(".")[0]


def add_edge(adjacency: dict[str, set[str]], left: str, right: str) -> None:
    left = base_bus(left)
    right = base_bus(right)
    if left == right:
        return
    adjacency.setdefault(left, set()).add(right)
    adjacency.setdefault(right, set()).add(left)


def feeder_adjacency() -> dict[str, set[str]]:
    dss(f'compile "{MASTER.resolve()}"')
    if dss.Error.Number():
        raise RuntimeError(dss.Error.Description())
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
            for left, right in zip(buses, buses[1:]):
                add_edge(adjacency, left, right)
        index = dss.Transformers.Next()
    return adjacency


def voltage_sensitivity_scores(
    metadata: pd.DataFrame, measurements: pd.DataFrame
) -> dict[str, float]:
    columns = metadata[["sample_id", "is_fault", "load_multiplier"]]
    frame = measurements.merge(columns, on="sample_id", validate="many_to_one")
    healthy = frame.loc[frame["is_fault"] == 0]
    faulted = frame.loc[frame["is_fault"] == 1].copy()
    if healthy.empty or faulted.empty:
        raise ValueError("Both healthy and faulted samples are required")

    coefficients: dict[str, tuple[float, float]] = {}
    for node, group in healthy.groupby("node", sort=False):
        x = group["load_multiplier"].to_numpy(dtype=float)
        y = group["voltage_pu"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, deg=1)
        coefficients[str(node)] = (float(slope), float(intercept))

    expected = np.empty(len(faulted), dtype=float)
    for position, (node, load_multiplier) in enumerate(
        zip(faulted["node"], faulted["load_multiplier"], strict=True)
    ):
        slope, intercept = coefficients[str(node)]
        expected[position] = slope * float(load_multiplier) + intercept
    faulted["absolute_residual"] = np.abs(
        faulted["voltage_pu"].to_numpy(dtype=float) - expected
    )
    faulted["bus"] = faulted["node"].map(base_bus)

    # Median guards the placement score against a few extreme low-resistance faults.
    scores = faulted.groupby("bus")["absolute_residual"].median()
    return {str(bus): float(score) for bus, score in scores.items()}


def coverage_metrics(
    adjacency: dict[str, set[str]], candidate_buses: list[str], sensors: list[str]
) -> dict[str, float | int]:
    distance = {bus: math.inf for bus in candidate_buses}
    queue: deque[str] = deque()
    for sensor in sensors:
        if sensor in distance:
            distance[sensor] = 0
            queue.append(sensor)
    while queue:
        bus = queue.popleft()
        for neighbor in adjacency.get(bus, set()):
            if neighbor in distance and math.isinf(distance[neighbor]):
                distance[neighbor] = distance[bus] + 1
                queue.append(neighbor)
    finite = [value for value in distance.values() if math.isfinite(value)]
    unreachable = len(distance) - len(finite)
    return {
        "mean_nearest_sensor_hops": float(np.mean(finite)) if finite else math.inf,
        "max_nearest_sensor_hops": int(max(finite)) if finite else -1,
        "unreachable_buses": unreachable,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--measurements", type=Path, default=DEFAULT_MEASUREMENTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--budgets", type=int, nargs="+", default=[5, 10, 15, 20, 30])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = pd.read_csv(args.metadata)
    measurements = pd.read_csv(args.measurements)
    adjacency = feeder_adjacency()
    measurement_buses = sorted({base_bus(node) for node in measurements["node"].unique()})
    candidates = [bus for bus in measurement_buses if bus not in SOURCE_BUSES]
    if max(args.budgets) > len(candidates):
        raise ValueError("A sensor budget exceeds the number of candidate buses")

    sensitivity = voltage_sensitivity_scores(metadata, measurements)
    rng = random.Random(args.seed)
    random_ranking = candidates.copy()
    rng.shuffle(random_ranking)
    degree_ranking = sorted(
        candidates,
        key=lambda bus: (-len(adjacency.get(bus, set())), bus),
    )
    sensitivity_ranking = sorted(
        candidates,
        key=lambda bus: (-sensitivity.get(bus, -math.inf), bus),
    )
    rankings = {
        "random": random_ranking,
        "degree_centrality": degree_ranking,
        "voltage_fault_sensitivity": sensitivity_ranking,
    }

    placements: dict[str, dict[str, object]] = {}
    for method, ranking in rankings.items():
        placements[method] = {}
        for budget in sorted(set(args.budgets)):
            sensors = ranking[:budget]
            placements[method][str(budget)] = {
                "sensors": sensors,
                "coverage": coverage_metrics(adjacency, candidates, sensors),
            }

    report = {
        "seed": args.seed,
        "candidate_bus_count": len(candidates),
        "budgets": sorted(set(args.budgets)),
        "placement_scope": "Base topology and pilot SLG data; baseline only",
        "placements": placements,
        "top_voltage_sensitivity_scores": sorted(
            sensitivity.items(), key=lambda item: (-item[1], item[0])
        )[:30],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Candidate buses: {len(candidates)}")
    for method in placements:
        metrics = placements[method][str(max(args.budgets))]["coverage"]
        print(f"{method}, budget={max(args.budgets)}: {metrics}")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

