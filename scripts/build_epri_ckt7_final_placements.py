"""Build topology-only placements for the final Circuit 7 confirmation."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from opendssdirect import dss

from build_ieee8500_placements import distance_matrix
from develop_ieee8500_hierarchical import topology_zones
from generate_epri_ckt5_dataset import primary_candidates


ROOT = Path(__file__).resolve().parents[1]
MASTER = (ROOT / "data" / "external" / "epri_ckt7" / "Master_ckt7.dss").resolve()
BUSES = ROOT / "data" / "processed" / "epri_ckt7_final_external_buses.json"
OUTPUT = ROOT / "results" / "epri_ckt7_final_placements.json"
ZONE_MAP = ROOT / "results" / "epri_ckt7_topology_zones.json"
TAU = 30.0
LINES_PER_ZONE = 10
RANDOM_REPEATS = 50
SEED = 20260718


def adjacency(buses: list[str]) -> tuple[dict[str, set[str]], list[object]]:
    candidates, generated_buses = primary_candidates(master=MASTER)
    if generated_buses != buses:
        raise RuntimeError("Circuit 7 candidate-bus order changed")
    graph = {bus: set() for bus in buses}
    for candidate in candidates:
        dss.Lines.Name(candidate.line)
        endpoints = [value.lower().split(".")[0] for value in dss.CktElement.BusNames()]
        if len(endpoints) >= 2 and endpoints[0] in graph and endpoints[1] in graph:
            graph[endpoints[0]].add(endpoints[1])
            graph[endpoints[1]].add(endpoints[0])
    return graph, candidates


def facility_ranking(similarity: np.ndarray, budget: int) -> list[int]:
    selected: list[int] = []
    covered = np.zeros(similarity.shape[1], dtype=np.float64)
    while len(selected) < budget:
        gains = np.full(similarity.shape[0], -np.inf)
        for candidate in range(similarity.shape[0]):
            if candidate in selected:
                continue
            gains[candidate] = np.mean(
                np.maximum(covered, similarity[candidate]) - covered
            )
        selected.append(int(np.argmax(gains)))
        covered = np.maximum(covered, similarity[selected[-1]])
    return selected


def main() -> None:
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    graph, candidates = adjacency(buses)
    distances = distance_matrix(graph, buses)
    zone_count = math.ceil(len(candidates) / LINES_PER_ZONE)
    anchors, assignment = topology_zones(
        buses,
        graph,
        distances,
        [candidate.bus for candidate in candidates],
        zone_count,
    )
    line_to_zone = {candidate.line: assignment[candidate.bus] for candidate in candidates}
    budget = math.ceil(0.10 * len(buses))
    similarity = np.where(
        distances < len(buses), np.exp(-distances / TAU), 0.0
    )
    rankings: dict[str, list[int]] = {
        "facility_coverage_tau_30": facility_ranking(similarity, budget),
        "degree_ranking": list(
            np.argsort(
                -np.array([len(graph[bus]) for bus in buses]), kind="stable"
            )[:budget]
        ),
    }
    for repeat in range(RANDOM_REPEATS):
        values = list(range(len(buses)))
        random.Random(SEED + repeat).shuffle(values)
        rankings[f"random_{repeat:02d}"] = values[:budget]
    placements: dict[str, object] = {}
    for method, selected in rankings.items():
        nearest = distances[selected].min(axis=0)
        placements[method] = {
            str(budget): {
                "sensors": [buses[index] for index in selected],
                "mean_nearest_hops": float(nearest.mean()),
                "uncovered_buses": int(np.sum(nearest >= len(buses))),
            }
        }
    report = {
        "protocol_id": "phase8_epri_ckt7_final_external_v1",
        "placement_uses_measurements_or_labels": False,
        "validation_or_test_used": False,
        "candidate_buses": len(buses),
        "faulted_lines": len(candidates),
        "zones": zone_count,
        "sensor_budget": budget,
        "tau_hops": TAU,
        "placements": placements,
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    counts: dict[int, int] = {}
    for zone in line_to_zone.values():
        counts[zone] = counts.get(zone, 0) + 1
    zone_report = {
        "construction": "topology-only farthest-point graph Voronoi",
        "anchors": anchors,
        "line_to_zone": line_to_zone,
        "zone_line_counts": {str(key): value for key, value in sorted(counts.items())},
        "zone_count": zone_count,
        "minimum_lines_per_zone": min(counts.values()),
        "median_lines_per_zone": float(np.median(list(counts.values()))),
        "maximum_lines_per_zone": max(counts.values()),
    }
    ZONE_MAP.write_text(json.dumps(zone_report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in report if key != "placements"}, indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {ZONE_MAP}")


if __name__ == "__main__":
    main()
