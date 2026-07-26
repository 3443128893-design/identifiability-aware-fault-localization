"""Build fixed-alpha placements for distance-kernel sensitivity analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_phase4_placements import all_distances, topology_adjacency
from build_phase5_placements import (
    METADATA,
    SPLITS,
    TRAIN_TOPOLOGIES,
    VALIDATION_TOPOLOGY,
    fisher_discriminability,
    mean_nearest_hops,
    submodular_ranking,
    training_bus_responses,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "phase5_tau_sensor_placements.json"
TAUS = (1.0, 2.0, 3.0, 5.0, 8.0)
ALPHA = 0.25
BUDGET = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--measurements", type=Path)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = args.metadata.resolve()
    measurements_path = args.measurements.resolve() if args.measurements else None
    splits_path = args.splits.resolve()
    output_path = args.output.resolve()
    metadata = pd.read_csv(metadata_path)
    splits = pd.read_csv(splits_path)
    train_fault = metadata.merge(
        splits[["scenario_id", "split", "operational_prefault"]], on="scenario_id"
    )
    train_fault = train_fault.loc[
        (train_fault["split"] == "train")
        & (train_fault["operational_prefault"] == 1)
        & (train_fault["is_fault"] == 1)
    ]
    training_ids = set(train_fault["scenario_id"].astype(int))
    response_args = {}
    if measurements_path is not None:
        response_args["measurements"] = measurements_path
    responses = training_bus_responses(
        training_ids,
        train_fault[["scenario_id", "faulted_element"]],
        **response_args,
    )
    discriminability = fisher_discriminability(responses)
    candidates = sorted(str(bus) for bus in responses["bus"].unique() if str(bus) != "150")
    train_distances = {
        topology_id: all_distances(topology_adjacency(topology_id), candidates)
        for topology_id in TRAIN_TOPOLOGIES
    }
    validation_distances = {
        VALIDATION_TOPOLOGY: all_distances(
            topology_adjacency(VALIDATION_TOPOLOGY), candidates
        )
    }
    placements: dict[str, dict[str, object]] = {}
    for tau in TAUS:
        similarity = np.zeros((len(candidates), len(candidates)), dtype=np.float64)
        for distances in train_distances.values():
            for sensor_index, sensor in enumerate(candidates):
                similarity[sensor_index] += np.array(
                    [
                        np.exp(-distances[sensor][target] / tau)
                        for target in candidates
                    ]
                )
        similarity /= len(train_distances)
        ranking = submodular_ranking(
            candidates, similarity, discriminability, alpha=ALPHA
        )
        sensors = ranking[:BUDGET]
        method = f"submodular_tau_{tau:g}"
        placements[method] = {
            str(BUDGET): {
                "sensors": sensors,
                "train_mean_nearest_hops": mean_nearest_hops(
                    sensors, candidates, train_distances
                ),
                "validation_mean_nearest_hops": mean_nearest_hops(
                    sensors, candidates, validation_distances
                ),
                "mean_training_fisher": float(
                    np.mean([discriminability.get(bus, 0.0) for bus in sensors])
                ),
            }
        }
    report = {
        "seed": args.seed,
        "alpha": ALPHA,
        "tau_grid": list(TAUS),
        "budgets": [BUDGET],
        "test_split_used": False,
        "placements": placements,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for method, values in placements.items():
        print(method, values[str(BUDGET)])
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
