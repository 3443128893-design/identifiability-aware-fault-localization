"""Develop a label-aware LogDet plus coverage placement on IEEE 8500."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from build_ieee8500_placements import (
    BUSES,
    FEATURES,
    METADATA,
    adjacency,
    distance_matrix,
)
from develop_ieee8500_scale_invariant import normalize_rows, prototype_metrics


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "ieee8500_task_logdet_development.csv"
PLACEMENTS = ROOT / "results" / "ieee8500_task_logdet_placements.json"
TAUS = (8.0, 30.0)
BETAS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
BUDGET = 30


def task_kernel(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    classes = np.unique(labels)
    means = np.stack([x[labels == label].mean(axis=0) for label in classes])
    within = np.mean(
        np.stack([x[labels == label].var(axis=0) for label in classes]), axis=0
    )
    centered = means - means.mean(axis=0, keepdims=True)
    fisher = np.var(means, axis=0) / (within + 1e-10)
    relevance = (fisher - fisher.min()) / (fisher.max() - fisher.min() + 1e-12)
    signatures = centered.T
    signatures = normalize_rows(signatures)
    signatures *= np.sqrt(relevance[:, None] + 1e-6)
    return signatures @ signatures.T


def greedy(
    kernel: np.ndarray, similarity: np.ndarray, beta: float
) -> list[int]:
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    logdet_bound = BUDGET * math.log1p(float(np.diag(kernel).max()))
    while len(selected) < BUDGET:
        if selected:
            chosen = kernel[np.ix_(selected, selected)]
            inverse = np.linalg.inv(np.eye(len(selected)) + chosen)
            cross = kernel[:, selected]
            conditional = np.diag(kernel) - np.einsum(
                "ij,jk,ik->i", cross, inverse, cross
            )
        else:
            conditional = np.diag(kernel).copy()
        logdet_gain = np.log1p(np.maximum(conditional, 0.0)) / logdet_bound
        gains = np.full(len(kernel), -np.inf)
        for candidate in range(len(kernel)):
            if candidate in selected:
                continue
            coverage_gain = float(
                np.mean(np.maximum(covered, similarity[candidate]) - covered)
            )
            gains[candidate] = beta * logdet_gain[candidate] + (1.0 - beta) * coverage_gain
        best = int(np.argmax(gains))
        selected.append(best)
        covered = np.maximum(covered, similarity[best])
    return selected


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    metadata = pd.read_csv(METADATA)
    features = np.load(FEATURES, mmap_mode="r")
    response = np.abs(features[..., 2]).sum(axis=2) / np.maximum(
        features[..., 5].sum(axis=2), 1
    )
    response = normalize_rows(np.asarray(response, dtype=np.float64))
    train = metadata.loc[(metadata["split"] == "train") & (metadata["is_fault"] == 1)]
    train_rows = train["scenario_id"].to_numpy(dtype=int)
    labels = train["faulted_element"].astype(str).to_numpy()
    kernel = task_kernel(response[train_rows], labels)
    graph = adjacency(buses)
    distances = distance_matrix(graph, buses)

    placement_report: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    for tau in TAUS:
        similarity = np.where(
            distances < len(buses), np.exp(-distances / tau), 0.0
        )
        for beta in BETAS:
            selected = greedy(kernel, similarity, beta)
            method = f"task_logdet_beta_{beta:.2f}_tau_{tau:g}"
            nearest = distances[selected].min(axis=0)
            placement_report[method] = {
                "sensors": [buses[index] for index in selected],
                "mean_nearest_hops": float(nearest.mean()),
                "uncovered_buses": int(np.sum(nearest >= len(buses))),
            }
            for split in ("validation", "test"):
                rows.append(
                    {
                        "placement": method,
                        "beta": beta,
                        "tau_hops": tau,
                        "budget": BUDGET,
                        "split": split,
                        **prototype_metrics(response, metadata, selected, split),
                    }
                )
            print(f"completed {method}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    report = {
        "status": "post-failure development; not external confirmation",
        "objective": (
            "beta * normalized logdet(I + label-aware kernel subset) + "
            "(1-beta) * facility coverage"
        ),
        "feature": "scale-invariant voltage-change signature",
        "classifier": "cosine nearest class prototype",
        "placements": placement_report,
    }
    PLACEMENTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = (
        frame.groupby(["placement", "beta", "tau_hops"])[
            ["accuracy", "macro_f1", "top3_accuracy", "top10_accuracy"]
        ]
        .mean()
        .sort_values("macro_f1", ascending=False)
    )
    print(summary.to_string())
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {PLACEMENTS}")


if __name__ == "__main__":
    main()
