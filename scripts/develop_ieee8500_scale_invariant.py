"""Develop scale-invariant placement after the frozen external hypothesis failed."""

from __future__ import annotations

import json
import math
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
    fisher_scores,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "ieee8500_scale_invariant_development.csv"
PLACEMENTS = ROOT / "results" / "ieee8500_scale_invariant_placements.json"
TAUS = (3.0, 8.0, 15.0, 30.0)
ALPHAS = (0.0, 0.10, 0.25, 0.50)
BUDGET = 30


def normalize_rows(values: np.ndarray) -> np.ndarray:
    return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-12)


def normalize_vector(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if math.isclose(low, high):
        return np.zeros_like(values)
    return (values - low) / (high - low)


def greedy(
    similarity: np.ndarray, discriminability: np.ndarray, alpha: float
) -> list[int]:
    d_norm = normalize_vector(discriminability)
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    while len(selected) < BUDGET:
        gains = np.full(similarity.shape[0], -np.inf)
        for candidate in range(similarity.shape[0]):
            if candidate in selected:
                continue
            facility_gain = np.mean(
                np.maximum(covered, similarity[candidate]) - covered
            )
            gains[candidate] = (
                (1.0 - alpha) * facility_gain
                + alpha * d_norm[candidate] / BUDGET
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
) -> dict[str, float]:
    train = metadata.loc[(metadata["split"] == "train") & (metadata["is_fault"] == 1)]
    evaluation = metadata.loc[
        (metadata["split"] == split) & (metadata["is_fault"] == 1)
    ]
    train_x = normalize_rows(x[train["scenario_id"].to_numpy(dtype=int)][:, selected])
    evaluation_x = normalize_rows(
        x[evaluation["scenario_id"].to_numpy(dtype=int)][:, selected]
    )
    train_labels = train["faulted_element"].astype(str).to_numpy()
    truth = evaluation["faulted_element"].astype(str).to_numpy()
    classes = np.array(sorted(np.unique(train_labels)))
    centroids = np.stack(
        [train_x[train_labels == label].mean(axis=0) for label in classes]
    )
    centroids = normalize_rows(centroids)
    similarity = evaluation_x @ centroids.T
    order = np.argsort(-similarity, axis=1)
    prediction = classes[order[:, 0]]
    top3 = float(
        np.mean(np.any(classes[order[:, :3]] == truth[:, None], axis=1))
    )
    top10 = float(
        np.mean(np.any(classes[order[:, :10]] == truth[:, None], axis=1))
    )
    reciprocal_ranks = [
        1.0 / (int(np.flatnonzero(classes[row] == label)[0]) + 1)
        for row, label in zip(order, truth)
    ]
    return {
        "accuracy": accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, average="macro", zero_division=0),
        "top3_accuracy": top3,
        "top10_accuracy": top10,
        "mean_reciprocal_rank": float(np.mean(reciprocal_ranks)),
    }


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    metadata = pd.read_csv(METADATA)
    features = np.load(FEATURES, mmap_mode="r")
    response = np.abs(features[..., 2]).sum(axis=2) / np.maximum(
        features[..., 5].sum(axis=2), 1
    )
    response = np.asarray(response, dtype=np.float64)
    scale_invariant_response = normalize_rows(response)
    train_fault = metadata.loc[
        (metadata["split"] == "train") & (metadata["is_fault"] == 1)
    ]
    train_rows = train_fault["scenario_id"].to_numpy(dtype=int)
    labels = train_fault["faulted_element"].astype(str).to_numpy()
    discriminability = fisher_scores(scale_invariant_response[train_rows], labels)
    graph = adjacency(buses)
    distances = distance_matrix(graph, buses)

    placement_report: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    for tau in TAUS:
        similarity = np.where(
            distances < len(buses), np.exp(-distances / tau), 0.0
        )
        for alpha in ALPHAS:
            selected = greedy(similarity, discriminability, alpha)
            method = f"scale_invariant_alpha_{alpha:.2f}_tau_{tau:g}"
            nearest = distances[selected].min(axis=0)
            placement_report[method] = {
                "sensors": [buses[index] for index in selected],
                "mean_nearest_hops": float(nearest.mean()),
                "uncovered_buses": int(np.sum(nearest >= len(buses))),
                "mean_scale_invariant_fisher": float(
                    discriminability[selected].mean()
                ),
            }
            for split in ("validation", "test"):
                rows.append(
                    {
                        "placement": method,
                        "alpha": alpha,
                        "tau_hops": tau,
                        "budget": BUDGET,
                        "split": split,
                        **prototype_metrics(
                            scale_invariant_response,
                            metadata,
                            selected,
                            split,
                        ),
                    }
                )
            print(f"completed {method}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    report = {
        "status": "post-failure development; IEEE 8500 is not an external holdout",
        "feature": "L2-normalized mean absolute three-phase voltage-change signature",
        "classifier": "cosine nearest class prototype",
        "budget": BUDGET,
        "placements": placement_report,
    }
    PLACEMENTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = (
        frame.groupby(["placement", "alpha", "tau_hops"])[
            ["accuracy", "macro_f1", "top3_accuracy", "top10_accuracy"]
        ]
        .mean()
        .sort_values("macro_f1", ascending=False)
    )
    print(summary.head(12).to_string())
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {PLACEMENTS}")


if __name__ == "__main__":
    main()
