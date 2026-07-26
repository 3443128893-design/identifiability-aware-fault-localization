"""Build discriminability-aware multi-topology submodular sensor placements."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from build_phase4_placements import all_distances, topology_adjacency
from gridfault.scenarios import base_bus


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
MEASUREMENTS = ROOT / "data" / "interim" / "ieee123_phase5_measurements.csv.gz"
SPLITS = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
OUTPUT = ROOT / "results" / "phase5_sensor_placements.json"
BUDGETS = (5, 10, 15, 20, 30)
ALPHAS = (0.25, 0.50, 0.75)
TRAIN_TOPOLOGIES = ("base", "tie7_open_l51", "tie7_open_l45", "tie7_open_l36")
VALIDATION_TOPOLOGY = "tie7_open_l68"
TAU_HOPS = 3.0


def normalized(values: dict[str, float]) -> dict[str, float]:
    low = min(values.values())
    high = max(values.values())
    if math.isclose(low, high):
        return {key: 0.0 for key in values}
    return {key: (value - low) / (high - low) for key, value in values.items()}


def training_bus_responses(
    training_fault_ids: set[int],
    labels: pd.DataFrame,
    measurements: Path = MEASUREMENTS,
) -> pd.DataFrame:
    partial: list[pd.DataFrame] = []
    columns = ["scenario_id", "node", "voltage_change_pu"]
    for chunk in pd.read_csv(measurements, usecols=columns, chunksize=500_000):
        chunk = chunk.loc[chunk["scenario_id"].isin(training_fault_ids)].copy()
        if chunk.empty:
            continue
        chunk["bus"] = chunk["node"].map(base_bus)
        chunk["absolute_change"] = chunk["voltage_change_pu"].abs()
        grouped = (
            chunk.groupby(["scenario_id", "bus"])["absolute_change"]
            .agg(["sum", "count"])
            .reset_index()
        )
        partial.append(grouped)
    aggregate = pd.concat(partial, ignore_index=True)
    aggregate = (
        aggregate.groupby(["scenario_id", "bus"], as_index=False)[["sum", "count"]]
        .sum()
    )
    aggregate["response"] = aggregate["sum"] / aggregate["count"]
    return aggregate.merge(labels, on="scenario_id", validate="many_to_one")


def fisher_discriminability(responses: pd.DataFrame) -> dict[str, float]:
    scores: dict[str, float] = {}
    for bus, group in responses.groupby("bus", sort=False):
        by_class = group.groupby("faulted_element")["response"]
        class_means = by_class.mean().to_numpy(dtype=float)
        within_variance = by_class.var(ddof=0).fillna(0.0).mean()
        between_variance = float(np.var(class_means, ddof=0))
        scores[str(bus)] = between_variance / (float(within_variance) + 1e-10)
    return scores


def similarity_matrix(
    candidates: list[str],
    distances_by_topology: dict[str, dict[str, dict[str, int]]],
) -> np.ndarray:
    matrix = np.zeros((len(candidates), len(candidates)), dtype=np.float64)
    for topology_distances in distances_by_topology.values():
        for sensor_index, sensor in enumerate(candidates):
            matrix[sensor_index] += np.array(
                [
                    math.exp(-topology_distances[sensor][target] / TAU_HOPS)
                    for target in candidates
                ]
            )
    matrix /= len(distances_by_topology)
    return matrix


def submodular_ranking(
    candidates: list[str],
    similarity: np.ndarray,
    discriminability: dict[str, float],
    alpha: float,
) -> list[str]:
    d_norm = normalized({bus: discriminability.get(bus, 0.0) for bus in candidates})
    selected: list[int] = []
    covered = np.zeros(len(candidates), dtype=np.float64)
    while len(selected) < max(BUDGETS):
        best_index = -1
        best_gain = -math.inf
        for index, bus in enumerate(candidates):
            if index in selected:
                continue
            facility_gain = float(np.mean(np.maximum(covered, similarity[index]) - covered))
            modular_gain = d_norm[bus] / max(BUDGETS)
            gain = (1.0 - alpha) * facility_gain + alpha * modular_gain
            if gain > best_gain or (
                math.isclose(gain, best_gain) and bus < candidates[best_index]
            ):
                best_gain = gain
                best_index = index
        selected.append(best_index)
        covered = np.maximum(covered, similarity[best_index])
    return [candidates[index] for index in selected]


def mean_nearest_hops(
    sensors: list[str],
    candidates: list[str],
    distances_by_topology: dict[str, dict[str, dict[str, int]]],
) -> float:
    values = [
        min(topology_distances[sensor][target] for sensor in sensors)
        for topology_distances in distances_by_topology.values()
        for target in candidates
    ]
    return float(np.mean(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--measurements", type=Path, default=MEASUREMENTS)
    parser.add_argument("--splits", type=Path, default=SPLITS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=20260713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_path = args.metadata.resolve()
    measurements_path = args.measurements.resolve()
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
    responses = training_bus_responses(
        training_ids,
        train_fault[["scenario_id", "faulted_element"]],
        measurements=measurements_path,
    )
    discriminability = fisher_discriminability(responses)
    candidates = sorted(bus for bus in responses["bus"].unique() if bus != "150")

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
    similarity = similarity_matrix(candidates, train_distances)
    rng = random.Random(args.seed)
    random_ranking = candidates.copy()
    rng.shuffle(random_ranking)
    degree = {
        bus: float(
            np.mean([len(adjacency.get(bus, set())) for adjacency in train_adjacencies.values()])
        )
        for bus in candidates
    }
    rankings = {
        "random": random_ranking[: max(BUDGETS)],
        "mean_degree": sorted(candidates, key=lambda bus: (-degree[bus], bus))[
            : max(BUDGETS)
        ],
        "fisher_discriminability": sorted(
            candidates, key=lambda bus: (-discriminability.get(bus, 0.0), bus)
        )[: max(BUDGETS)],
        "facility_coverage": submodular_ranking(
            candidates, similarity, discriminability, alpha=0.0
        ),
    }
    for alpha in ALPHAS:
        rankings[f"submodular_alpha_{alpha:.2f}"] = submodular_ranking(
            candidates, similarity, discriminability, alpha=alpha
        )

    placements: dict[str, dict[str, object]] = {}
    for method, ranking in rankings.items():
        placements[method] = {}
        for budget in BUDGETS:
            sensors = ranking[:budget]
            placements[method][str(budget)] = {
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

    report = {
        "seed": args.seed,
        "candidate_bus_count": len(candidates),
        "training_fault_scenarios": len(training_ids),
        "training_topologies": list(TRAIN_TOPOLOGIES),
        "validation_topology": VALIDATION_TOPOLOGY,
        "test_topology_used": False,
        "budgets": list(BUDGETS),
        "facility_similarity": f"exp(-shortest_path_hops/{TAU_HOPS}) averaged over training topologies",
        "objective": (
            "alpha * sum(normalized Fisher)/max_budget + "
            "(1-alpha) * multi-topology facility-location coverage"
        ),
        "property": (
            "Nonnegative modular plus facility-location objective is monotone "
            "submodular under a cardinality constraint; standard greedy bound applies."
        ),
        "placements": placements,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for method in placements:
        row = placements[method]["30"]
        print(
            f"{method}: train_hops={row['train_mean_nearest_hops']:.3f}, "
            f"val_hops={row['validation_mean_nearest_hops']:.3f}, "
            f"fisher={row['mean_training_fisher']:.5f}"
        )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
