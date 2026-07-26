"""Build IEEE 123 facility placements using positive-sequence electrical distance.

This is a development-only engineering ablation.  It never reads the locked
test split or any fault label.  Edge weights are positive-sequence series-
impedance magnitudes.  Transformer weights are referred to the active primary
winding.  A pooled median edge impedance makes the kernel scale portable
across the training topologies.
"""

from __future__ import annotations

import heapq
import json
import math
from pathlib import Path

import numpy as np
from opendssdirect import dss

from build_phase4_placements import MASTER
from build_phase5_placements import TRAIN_TOPOLOGIES, VALIDATION_TOPOLOGY
from gridfault.scenarios import SourceStrength, TOPOLOGIES, base_bus, compile_scenario


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase5_dense_features.npz"
HOP_PLACEMENTS = ROOT / "results" / "phase5_zone_logdet_placements.json"
OUTPUT = ROOT / "results" / "phase10_electrical_distance_placements.json"
TAUS = (1.0, 2.0, 3.0, 5.0, 8.0)
BUDGET = 30


def add_edge(graph: dict[str, dict[str, float]], left: str, right: str, weight: float) -> None:
    left, right = base_bus(left), base_bus(right)
    if left == right or "_open" in left or "_open" in right:
        return
    weight = max(float(weight), 1e-9)
    graph.setdefault(left, {})[right] = min(graph.get(left, {}).get(right, math.inf), weight)
    graph.setdefault(right, {})[left] = min(graph.get(right, {}).get(left, math.inf), weight)


def electrical_adjacency(topology_id: str) -> dict[str, dict[str, float]]:
    compile_scenario(
        MASTER,
        source=SourceStrength(),
        topology=TOPOLOGIES[topology_id],
        load_multiplier=1.0,
        pv_penetration=0.0,
        irradiance=0.0,
    )
    graph: dict[str, dict[str, float]] = {}
    index = dss.Lines.First()
    while index:
        buses = dss.CktElement.BusNames()
        if dss.CktElement.Enabled() and len(buses) >= 2:
            z1 = math.hypot(float(dss.Lines.R1()), float(dss.Lines.X1()))
            add_edge(graph, buses[0], buses[1], z1 * float(dss.Lines.Length()))
        index = dss.Lines.Next()

    index = dss.Transformers.First()
    while index:
        buses = dss.CktElement.BusNames()
        if dss.CktElement.Enabled() and len(buses) >= 2:
            dss.Transformers.Wdg(1)
            kv = max(float(dss.Transformers.kV()), 1e-6)
            kva = max(float(dss.Transformers.kVA()), 1e-6)
            z_base = 1000.0 * kv * kv / kva
            r_pu = float(dss.Transformers.R()) / 100.0
            x_pu = float(dss.Transformers.Xhl()) / 100.0
            z_primary = z_base * math.hypot(r_pu, x_pu)
            for left, right in zip(buses, buses[1:], strict=False):
                add_edge(graph, left, right, z_primary)
        index = dss.Transformers.Next()
    return graph


def dijkstra(graph: dict[str, dict[str, float]], source: str) -> dict[str, float]:
    distances = {source: 0.0}
    queue = [(0.0, source)]
    while queue:
        distance, bus = heapq.heappop(queue)
        if distance != distances[bus]:
            continue
        for neighbor, weight in graph.get(bus, {}).items():
            proposal = distance + weight
            if proposal < distances.get(neighbor, math.inf):
                distances[neighbor] = proposal
                heapq.heappush(queue, (proposal, neighbor))
    return distances


def distance_matrix(
    graph: dict[str, dict[str, float]], candidates: list[str], scale: float
) -> np.ndarray:
    matrix = np.full((len(candidates), len(candidates)), np.inf, dtype=np.float64)
    for row, source in enumerate(candidates):
        distances = dijkstra(graph, source)
        for column, target in enumerate(candidates):
            if target in distances:
                matrix[row, column] = distances[target] / scale
    if not np.isfinite(matrix).all():
        raise RuntimeError("Electrical-distance graph is disconnected over candidate buses")
    return matrix


def mean_nearest(selected: list[int], matrices: dict[str, np.ndarray]) -> float:
    return float(np.mean([matrix[selected].min(axis=0).mean() for matrix in matrices.values()]))


def facility_ranking(similarity: np.ndarray, budget: int) -> list[int]:
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    while len(selected) < budget:
        gains = np.full(similarity.shape[0], -np.inf)
        for candidate in range(similarity.shape[0]):
            if candidate in selected:
                continue
            gains[candidate] = float(
                np.mean(np.maximum(covered, similarity[candidate]) - covered)
            )
        selected.append(int(np.argmax(gains)))
        covered = np.maximum(covered, similarity[selected[-1]])
    return selected


def main() -> None:
    archive = np.load(FEATURES)
    candidates = sorted(str(bus) for bus in archive["buses"] if str(bus) != "150")
    graphs = {
        topology_id: electrical_adjacency(topology_id)
        for topology_id in (*TRAIN_TOPOLOGIES, VALIDATION_TOPOLOGY)
    }
    positive_edges = [
        weight
        for topology_id in TRAIN_TOPOLOGIES
        for left, neighbors in graphs[topology_id].items()
        for right, weight in neighbors.items()
        if left < right and weight > 0
    ]
    scale = float(np.median(positive_edges))
    matrices = {
        topology_id: distance_matrix(graph, candidates, scale)
        for topology_id, graph in graphs.items()
    }
    training = {key: matrices[key] for key in TRAIN_TOPOLOGIES}
    validation = {VALIDATION_TOPOLOGY: matrices[VALIDATION_TOPOLOGY]}

    placements: dict[str, dict[str, object]] = {}
    for tau in TAUS:
        similarity = np.mean(
            [np.exp(-matrix / tau) for matrix in training.values()], axis=0
        )
        selected = facility_ranking(similarity, BUDGET)
        method = f"electrical_facility_tau_{tau:g}"
        placements[method] = {
            str(BUDGET): {
                "sensors": [candidates[index] for index in selected],
                "train_mean_nearest_scaled_impedance": mean_nearest(selected, training),
                "validation_mean_nearest_scaled_impedance": mean_nearest(selected, validation),
            }
        }

    hop = json.loads(HOP_PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    placements["hop_facility_tau_8"] = {
        str(BUDGET): {
            "sensors": hop["zone_logdet_beta_0.00_tau_8"][str(BUDGET)]["sensors"]
        }
    }
    report = {
        "analysis_role": "development-only electrical-distance ablation",
        "locked_test_used": False,
        "distance": "shortest path of positive-sequence series-impedance magnitudes",
        "transformer_weight": "primary-referred magnitude from percent R and Xhl",
        "scale_ohm": scale,
        "scale_rule": "pooled median positive edge impedance over training topologies",
        "tau_grid": list(TAUS),
        "budgets": [BUDGET],
        "training_topologies": list(TRAIN_TOPOLOGIES),
        "validation_topology": VALIDATION_TOPOLOGY,
        "placements": placements,
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "placements"}, indent=2))
    for method, values in placements.items():
        print(method, values[str(BUDGET)]["sensors"][:5])
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
