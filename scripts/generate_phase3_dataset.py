"""Generate a stratified multi-topology IEEE 123-bus phase-3 dataset."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from opendssdirect import dss

from gridfault.scenarios import (
    SourceStrength,
    TOPOLOGIES,
    FaultCandidate,
    FaultSpec,
    add_fault,
    allowed_fault_specs,
    collect_fault_candidates,
    compile_scenario,
    solve,
)


ROOT = Path(__file__).resolve().parents[1]
MASTER = (ROOT / "data" / "external" / "ieee123" / "IEEE123Master.dss").resolve()
DEFAULT_OUTPUT = ROOT / "data" / "interim" / "ieee123_phase3"
PV_PENETRATIONS = (0.0, 0.2, 0.4, 0.6)
RESISTANCE_BINS = ((0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 100.0))


@dataclass(frozen=True)
class ScenarioRequest:
    topology_id: str
    candidate: FaultCandidate | None
    fault_spec: FaultSpec | None
    resistance_bin: tuple[float, float] | None


def log_uniform(rng: random.Random, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def make_schedule(
    *, samples_per_line: int, healthy_per_topology: int
) -> list[ScenarioRequest]:
    schedule: list[ScenarioRequest] = []
    source = SourceStrength()
    for topology_index, (topology_id, topology) in enumerate(TOPOLOGIES.items()):
        compile_scenario(
            MASTER,
            source=source,
            topology=topology,
            load_multiplier=1.0,
            pv_penetration=0.0,
            irradiance=1.0,
        )
        candidates = sorted(collect_fault_candidates(), key=lambda item: item.line)
        for candidate_index, candidate in enumerate(candidates):
            specs = allowed_fault_specs(candidate)
            for repeat in range(samples_per_line):
                fault_spec = specs[
                    (topology_index * samples_per_line + candidate_index + repeat)
                    % len(specs)
                ]
                resistance_bin = RESISTANCE_BINS[
                    (topology_index + candidate_index + repeat) % len(RESISTANCE_BINS)
                ]
                schedule.append(
                    ScenarioRequest(
                        topology_id=topology_id,
                        candidate=candidate,
                        fault_spec=fault_spec,
                        resistance_bin=resistance_bin,
                    )
                )
        schedule.extend(
            ScenarioRequest(topology_id, None, None, None)
            for _ in range(healthy_per_topology)
        )
    return schedule


def voltage_state() -> dict[str, tuple[float, float]]:
    names = dss.Circuit.AllNodeNames()
    magnitudes = dss.Circuit.AllBusMagPu()
    components = dss.Circuit.AllBusVolts()
    if len(names) != len(magnitudes) or len(components) != 2 * len(names):
        raise RuntimeError("Inconsistent OpenDSS voltage arrays")
    state: dict[str, tuple[float, float]] = {}
    for index, raw_name in enumerate(names):
        name = raw_name.lower()
        if "_open" in name.split(".")[0]:
            continue
        real = components[2 * index]
        imag = components[2 * index + 1]
        state[name] = (
            float(magnitudes[index]),
            math.degrees(math.atan2(imag, real)),
        )
    if len(state) != 274:
        raise RuntimeError(f"Expected 274 canonical nodes, found {len(state)}")
    return state


def active_power_kw(element_name: str) -> float:
    if not dss.Circuit.SetActiveElement(element_name):
        return 0.0
    powers = dss.CktElement.Powers()
    terminal_conductors = dss.CktElement.NumConductors()
    terminal_one = powers[: 2 * terminal_conductors : 2]
    return -sum(terminal_one)


def total_pv_output_kw() -> float:
    total = 0.0
    index = dss.PVsystems.First()
    while index:
        total += active_power_kw(f"pvsystem.{dss.PVsystems.Name()}")
        index = dss.PVsystems.Next()
    return total


def fault_current_a() -> float:
    if not dss.Circuit.SetActiveElement("fault.scenario_fault"):
        return float("nan")
    currents = dss.CktElement.CurrentsMagAng()[0::2]
    return max(currents) if currents else float("nan")


def run_scenario(
    scenario_id: int, request: ScenarioRequest, rng: random.Random
) -> tuple[dict[str, object], list[dict[str, object]]]:
    source = SourceStrength()
    topology = TOPOLOGIES[request.topology_id]
    load_multiplier = rng.uniform(0.60, 1.40)
    pv_penetration = rng.choice(PV_PENETRATIONS)
    irradiance = rng.uniform(0.30, 1.00) if pv_penetration else 0.0
    compile_scenario(
        MASTER,
        source=source,
        topology=topology,
        load_multiplier=load_multiplier,
        pv_penetration=pv_penetration,
        irradiance=irradiance,
    )
    solve()
    prefault = voltage_state()
    pv_output_kw = total_pv_output_kw()

    is_fault = request.candidate is not None
    resistance = (
        log_uniform(rng, request.resistance_bin)
        if request.resistance_bin is not None
        else None
    )
    if is_fault:
        dss("set controlmode=off")
        add_fault(
            request.candidate.bus,
            request.fault_spec,
            resistance,
        )
        solve()
    postfault = voltage_state()
    if prefault.keys() != postfault.keys():
        raise RuntimeError("Pre-fault and post-fault canonical node sets differ")

    measurements: list[dict[str, object]] = []
    for node in sorted(prefault):
        pre_magnitude, pre_angle = prefault[node]
        post_magnitude, post_angle = postfault[node]
        measurements.append(
            {
                "scenario_id": scenario_id,
                "node": node,
                "prefault_voltage_pu": pre_magnitude,
                "prefault_angle_deg": pre_angle,
                "postfault_voltage_pu": post_magnitude,
                "postfault_angle_deg": post_angle,
                "voltage_change_pu": post_magnitude - pre_magnitude,
            }
        )

    pre_values = [value[0] for value in prefault.values()]
    post_values = [value[0] for value in postfault.values()]
    spec = request.fault_spec
    candidate = request.candidate
    metadata: dict[str, object] = {
        "scenario_id": scenario_id,
        "feeder_id": "epri_ieee123_rev4166",
        "topology_id": request.topology_id,
        "opened_line": topology.opened_line or "NONE",
        "closed_tie": topology.closed_tie or "NONE",
        "is_fault": int(is_fault),
        "fault_type": spec.label if spec else "NONE",
        "fault_connection_model": spec.connection if spec else "NONE",
        "faulted_element": candidate.line if candidate else "NONE",
        "faulted_bus": candidate.bus if candidate else "NONE",
        "fault_resistance_ohm": resistance if resistance is not None else "",
        "load_multiplier": load_multiplier,
        "pv_nameplate_penetration": pv_penetration,
        "pv_irradiance": irradiance,
        "pv_output_kw_prefault": pv_output_kw,
        "source_mvasc3": source.mvasc3,
        "source_mvasc1": source.mvasc1,
        "fault_current_a": fault_current_a() if is_fault else 0.0,
        "prefault_voltage_min_pu": min(pre_values),
        "prefault_voltage_max_pu": max(pre_values),
        "postfault_voltage_min_pu": min(post_values),
        "postfault_voltage_max_pu": max(post_values),
        "canonical_node_count": len(postfault),
    }
    return metadata, measurements


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-line", type=int, default=3)
    parser.add_argument("--healthy-per-topology", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples_per_line <= 0 or args.healthy_per_topology < 0:
        raise ValueError("Sampling counts are invalid")
    output_prefix = args.output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    schedule = make_schedule(
        samples_per_line=args.samples_per_line,
        healthy_per_topology=args.healthy_per_topology,
    )
    rng.shuffle(schedule)

    metadata_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    measurement_path = output_prefix.with_name(output_prefix.name + "_measurements.csv.gz")
    with gzip.open(measurement_path, "wt", newline="", encoding="utf-8") as handle:
        writer: csv.DictWriter | None = None
        for scenario_id, request in enumerate(schedule):
            try:
                metadata, measurements = run_scenario(scenario_id, request, rng)
                metadata_rows.append(metadata)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=measurements[0].keys())
                    writer.writeheader()
                writer.writerows(measurements)
            except Exception as exc:
                failures.append(
                    {
                        "scenario_id": scenario_id,
                        "topology_id": request.topology_id,
                        "faulted_element": (
                            request.candidate.line if request.candidate else "NONE"
                        ),
                        "fault_type": request.fault_spec.label if request.fault_spec else "NONE",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            if (scenario_id + 1) % 250 == 0 or scenario_id + 1 == len(schedule):
                print(
                    f"attempted={scenario_id + 1}/{len(schedule)} "
                    f"successful={len(metadata_rows)} failed={len(failures)}"
                )

    metadata_path = output_prefix.with_name(output_prefix.name + "_metadata.csv")
    write_csv(metadata_path, metadata_rows)
    quality = {
        "attempted": len(schedule),
        "successful": len(metadata_rows),
        "failed": len(failures),
        "seed": args.seed,
        "samples_per_line_per_topology": args.samples_per_line,
        "healthy_per_topology": args.healthy_per_topology,
        "canonical_node_count": 274,
        "pv_model_scope": (
            "OpenDSS snapshot PVSystem operating-point model; not EMT-accurate "
            "inverter fault-current dynamics"
        ),
        "failures": failures,
    }
    quality_path = output_prefix.with_name(output_prefix.name + "_quality.json")
    quality_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(f"Wrote {metadata_path}")
    print(f"Wrote {measurement_path}")
    print(f"Wrote {quality_path}")
    if failures:
        raise RuntimeError(f"{len(failures)} scenarios failed; inspect quality log")


if __name__ == "__main__":
    main()

