"""Add mutual-information, mRMR, and D-optimal phase-5 placement baselines."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from build_phase4_placements import all_distances, topology_adjacency
from build_phase5_placements import (
    BUDGETS,
    METADATA,
    SPLITS,
    TRAIN_TOPOLOGIES,
    VALIDATION_TOPOLOGY,
    mean_nearest_hops,
    training_bus_responses,
)


ROOT = Path(__file__).resolve().parents[1]
BASE_PLACEMENTS = ROOT / "results" / "phase5_sensor_placements.json"
OUTPUT = ROOT / "results" / "phase5_sensor_placements_extended.json"
SEED = 20260713


def mrmr_ranking(
    candidates: list[str], relevance: np.ndarray, correlation: np.ndarray
) -> list[str]:
    rel = relevance / (relevance.max() + 1e-12)
    selected: list[int] = []
    while len(selected) < max(BUDGETS):
        best_index = -1
        best_score = -math.inf
        for index, bus in enumerate(candidates):
            if index in selected:
                continue
            redundancy = (
                float(np.mean(correlation[index, selected])) if selected else 0.0
            )
            score = float(rel[index]) - 0.5 * redundancy
            if score > best_score or (
                math.isclose(score, best_score) and bus < candidates[best_index]
            ):
                best_index, best_score = index, score
        selected.append(best_index)
    return [candidates[index] for index in selected]


def d_optimal_ranking(candidates: list[str], covariance: np.ndarray) -> list[str]:
    """Greedy log-det selection using conditional variances."""
    selected: list[int] = []
    jitter = 1e-6
    while len(selected) < max(BUDGETS):
        if not selected:
            gains = np.diag(covariance).copy()
        else:
            chosen = covariance[np.ix_(selected, selected)]
            inverse = np.linalg.pinv(chosen + jitter * np.eye(len(selected)))
            cross = covariance[:, selected]
            gains = np.diag(covariance) - np.einsum(
                "ij,jk,ik->i", cross, inverse, cross
            )
        gains[selected] = -np.inf
        best = max(
            range(len(candidates)),
            key=lambda index: (float(gains[index]), candidates[index]),
        )
        selected.append(best)
    return [candidates[index] for index in selected]


def main() -> None:
    metadata = pd.read_csv(METADATA)
    splits = pd.read_csv(SPLITS)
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
        training_ids, train_fault[["scenario_id", "faulted_element"]]
    )
    matrix = responses.pivot(
        index="scenario_id", columns="bus", values="response"
    ).fillna(0.0)
    labels = (
        train_fault.set_index("scenario_id").loc[matrix.index, "faulted_element"].to_numpy()
    )
    candidates = sorted(str(bus) for bus in matrix.columns if str(bus) != "150")
    x = matrix[candidates].to_numpy(dtype=np.float64)
    relevance = mutual_info_classif(
        x, labels, discrete_features=False, n_neighbors=5, random_state=SEED
    )
    correlation = np.abs(np.corrcoef(x, rowvar=False))
    correlation = np.nan_to_num(correlation, nan=0.0)
    covariance = np.cov(x, rowvar=False)

    rankings = {
        "mutual_information": [
            candidates[index]
            for index in sorted(
                range(len(candidates)),
                key=lambda index: (-float(relevance[index]), candidates[index]),
            )[: max(BUDGETS)]
        ],
        "mrmr_beta_0.5": mrmr_ranking(candidates, relevance, correlation),
        "d_optimal": d_optimal_ranking(candidates, covariance),
    }
    train_distances = {
        topology_id: all_distances(topology_adjacency(topology_id), candidates)
        for topology_id in TRAIN_TOPOLOGIES
    }
    validation_distances = {
        VALIDATION_TOPOLOGY: all_distances(
            topology_adjacency(VALIDATION_TOPOLOGY), candidates
        )
    }
    fisher_proxy = dict(zip(candidates, relevance))
    base = json.loads(BASE_PLACEMENTS.read_text(encoding="utf-8"))
    for method, ranking in rankings.items():
        base["placements"][method] = {}
        for budget in BUDGETS:
            sensors = ranking[:budget]
            base["placements"][method][str(budget)] = {
                "sensors": sensors,
                "train_mean_nearest_hops": mean_nearest_hops(
                    sensors, candidates, train_distances
                ),
                "validation_mean_nearest_hops": mean_nearest_hops(
                    sensors, candidates, validation_distances
                ),
                "mean_training_mutual_information": float(
                    np.mean([fisher_proxy[bus] for bus in sensors])
                ),
            }
    base["strong_baselines"] = {
        "mutual_information": "univariate training-only MI with 5-NN estimator",
        "mrmr_beta_0.5": "normalized MI minus 0.5 mean absolute correlation",
        "d_optimal": "greedy log-determinant via conditional variance",
        "test_split_used": False,
    }
    OUTPUT.write_text(json.dumps(base, indent=2), encoding="utf-8")
    for method, ranking in rankings.items():
        print(f"{method}: {ranking[:10]}")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
