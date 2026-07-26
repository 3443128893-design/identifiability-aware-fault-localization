"""Train an honest graph-filtered MLP fallback when native PyTorch is unavailable."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from opendssdirect import dss
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gridfault.scenarios import SourceStrength, TOPOLOGIES, base_bus, compile_scenario


ROOT = Path(__file__).resolve().parents[1]
MASTER = (ROOT / "data" / "external" / "ieee123" / "IEEE123Master.dss").resolve()
FEATURES = ROOT / "data" / "processed" / "phase4_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase3_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase3_split_manifest.csv"
PLACEMENTS = ROOT / "results" / "phase4_sensor_placements.json"
OUTPUT = ROOT / "results" / "phase4_graph_filter_mlp.csv"
SUMMARY = ROOT / "results" / "phase4_graph_filter_mlp_summary.json"
RUNS = {
    "train_voltage_sensitivity": (30,),
    "multi_topology_coverage": (15, 30),
    "hybrid_alpha_0.5": (10, 20, 30),
}


def add_edge(adjacency: dict[str, set[str]], left: str, right: str) -> None:
    left = base_bus(left)
    right = base_bus(right)
    if left == right or "_open" in left or "_open" in right:
        return
    adjacency.setdefault(left, set()).add(right)
    adjacency.setdefault(right, set()).add(left)


def normalized_adjacency(topology_id: str, buses: np.ndarray) -> np.ndarray:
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
        endpoints = dss.CktElement.BusNames()
        if dss.CktElement.Enabled() and len(endpoints) >= 2:
            add_edge(adjacency, endpoints[0], endpoints[1])
        index = dss.Lines.Next()
    index = dss.Transformers.First()
    while index:
        endpoints = dss.CktElement.BusNames()
        if dss.CktElement.Enabled() and len(endpoints) >= 2:
            for left, right in zip(endpoints, endpoints[1:], strict=False):
                add_edge(adjacency, left, right)
        index = dss.Transformers.Next()

    bus_index = {str(bus): position for position, bus in enumerate(buses)}
    matrix = np.eye(len(buses), dtype=np.float32)
    for left, neighbors in adjacency.items():
        if left not in bus_index:
            continue
        for right in neighbors:
            if right in bus_index:
                matrix[bus_index[left], bus_index[right]] = 1.0
    degree = matrix.sum(axis=1)
    scale = np.power(degree, -0.5)
    return scale[:, None] * matrix * scale[None, :]


def graph_filtered_features(
    tensor: np.ndarray,
    buses: np.ndarray,
    topology_ids: np.ndarray,
    sensors: list[str],
    matrices: dict[str, np.ndarray],
) -> np.ndarray:
    bus_index = {str(bus): position for position, bus in enumerate(buses)}
    sensor_positions = [bus_index[sensor] for sensor in sensors]
    base = tensor.reshape(len(tensor), len(buses), -1).copy()
    mask = np.zeros((len(buses),), dtype=np.float32)
    mask[sensor_positions] = 1.0
    base *= mask[None, :, None]
    base = np.concatenate(
        [base, np.broadcast_to(mask[None, :, None], (len(base), len(buses), 1))],
        axis=2,
    )
    output = np.empty((len(base), len(buses) * base.shape[2] * 3), dtype=np.float32)
    for topology_id in np.unique(topology_ids):
        rows = np.flatnonzero(topology_ids == topology_id)
        matrix = matrices[str(topology_id)]
        h0 = base[rows]
        h1 = np.einsum("ij,bjf->bif", matrix, h0, optimize=True)
        h2 = np.einsum("ij,bjf->bif", matrix, h1, optimize=True)
        output[rows] = np.concatenate([h0, h1, h2], axis=2).reshape(len(rows), -1)
    return output


def top_k_accuracy(
    truth: np.ndarray, probabilities: np.ndarray, classes: np.ndarray, k: int = 3
) -> float:
    indices = np.argpartition(probabilities, -k, axis=1)[:, -k:]
    labels = classes[indices]
    return float(np.mean([target in row for target, row in zip(truth, labels)]))


def main() -> None:
    archive = np.load(FEATURES)
    scenario_ids = archive["scenario_ids"]
    buses = archive["buses"]
    tensor = archive["x"]
    row_by_id = {int(value): index for index, value in enumerate(scenario_ids)}
    metadata = pd.read_csv(METADATA).merge(
        pd.read_csv(SPLITS)[["scenario_id", "split"]], on="scenario_id"
    )
    metadata["tensor_row"] = metadata["scenario_id"].map(row_by_id)
    training = metadata.loc[(metadata["split"] == "train") & (metadata["is_fault"] == 1)]
    validation = metadata.loc[
        (metadata["split"] == "validation") & (metadata["is_fault"] == 1)
    ]
    active = pd.concat([training, validation], ignore_index=True)
    rows = active["tensor_row"].to_numpy(dtype=int)
    topology_ids = active["topology_id"].to_numpy(dtype=str)
    matrices = {
        topology_id: normalized_adjacency(topology_id, buses)
        for topology_id in sorted(set(topology_ids))
    }
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))["placements"]

    results: list[dict[str, object]] = []
    training_count = len(training)
    for method, budgets in RUNS.items():
        for budget in budgets:
            sensors = placements[method][str(budget)]["sensors"]
            x = graph_filtered_features(
                tensor[rows], buses, topology_ids, sensors, matrices
            )
            model = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(128,),
                    activation="relu",
                    alpha=1e-3,
                    batch_size=64,
                    learning_rate_init=1e-3,
                    max_iter=250,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=20,
                    random_state=20260713,
                ),
            )
            started = time.perf_counter()
            model.fit(x[:training_count], training["faulted_element"].to_numpy())
            prediction = model.predict(x[training_count:])
            probabilities = model.predict_proba(x[training_count:])
            classes = model.classes_
            results.append(
                {
                    "placement": method,
                    "budget": budget,
                    "accuracy": accuracy_score(
                        validation["faulted_element"], prediction
                    ),
                    "macro_f1": f1_score(
                        validation["faulted_element"],
                        prediction,
                        average="macro",
                        zero_division=0,
                    ),
                    "top3_accuracy": top_k_accuracy(
                        validation["faulted_element"].to_numpy(),
                        probabilities,
                        classes,
                    ),
                    "fit_predict_seconds": time.perf_counter() - started,
                    "iterations": int(model.named_steps["mlpclassifier"].n_iter_),
                }
            )
            print(results[-1])

    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    best = sorted(results, key=lambda row: float(row["macro_f1"]), reverse=True)
    summary = {
        "model": "two fixed normalized-adjacency propagation steps + one-hidden-layer MLP",
        "is_trainable_gnn": False,
        "reason": "Native PyTorch DLL loading blocked by Windows code-integrity policy",
        "selection_split": "validation topology only",
        "test_split_evaluated": False,
        "results": best,
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()

