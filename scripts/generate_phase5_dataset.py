"""Generate the larger robust phase-5 dataset with non-fault operating drift."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from pathlib import Path

from opendssdirect import dss

from generate_phase3_dataset import (
    DEFAULT_OUTPUT,
    MASTER,
    PV_PENETRATIONS,
    ScenarioRequest,
    fault_current_a,
    log_uniform,
    make_schedule,
    total_pv_output_kw,
    voltage_state,
    write_csv,
)
from gridfault.scenarios import SourceStrength, TOPOLOGIES, add_fault, compile_scenario, solve


ROOT = Path(__file__).resolve().parents[1]
PHASE5_OUTPUT = DEFAULT_OUTPUT.with_name("ieee123_phase5")
SOURCE_CASES = (
    SourceStrength(mvasc3=50.0, mvasc1=35.0),
    SourceStrength(mvasc3=100.0, mvasc1=70.0),
    SourceStrength(mvasc3=200.0, mvasc1=140.0),
)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def run_scenario(
    scenario_id: int, request: ScenarioRequest, rng: random.Random
) -> tuple[dict[str, object], list[dict[str, object]]]:
    source = rng.choice(SOURCE_CASES)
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
    post_load_multiplier = load_multiplier
    post_irradiance = irradiance
    if is_fault:
        dss("set controlmode=off")
        add_fault(request.candidate.bus, request.fault_spec, resistance)
        solve()
        postevent = voltage_state()
    else:
        post_load_multiplier = clamp(
            load_multiplier * (1.0 + rng.uniform(-0.03, 0.03)), 0.60, 1.40
        )
        post_irradiance = (
            clamp(irradiance + rng.uniform(-0.05, 0.05), 0.0, 1.0)
            if pv_penetration
            else 0.0
        )
        compile_scenario(
            MASTER,
            source=source,
            topology=topology,
            load_multiplier=post_load_multiplier,
            pv_penetration=pv_penetration,
            irradiance=post_irradiance,
        )
        solve()
        postevent = voltage_state()

    if prefault.keys() != postevent.keys():
        raise RuntimeError("Pre-event and post-event canonical node sets differ")
    measurements: list[dict[str, object]] = []
    for node in sorted(prefault):
        pre_magnitude, pre_angle = prefault[node]
        post_magnitude, post_angle = postevent[node]
        angle_change = (post_angle - pre_angle + 180.0) % 360.0 - 180.0
        measurements.append(
            {
                "scenario_id": scenario_id,
                "node": node,
                "prefault_voltage_pu": pre_magnitude,
                "prefault_angle_deg": pre_angle,
                "postevent_voltage_pu": post_magnitude,
                "postevent_angle_deg": post_angle,
                "voltage_change_pu": post_magnitude - pre_magnitude,
                "angle_change_deg": angle_change,
            }
        )

    pre_values = [value[0] for value in prefault.values()]
    post_values = [value[0] for value in postevent.values()]
    spec = request.fault_spec
    candidate = request.candidate
    metadata: dict[str, object] = {
        "scenario_id": scenario_id,
        "dataset_version": "ieee123_phase5_robust_v1",
        "feeder_id": "epri_ieee123_rev4166",
        "topology_id": request.topology_id,
        "opened_line": topology.opened_line or "NONE",
        "closed_tie": topology.closed_tie or "NONE",
        "is_fault": int(is_fault),
        "event_type": "electrical_fault" if is_fault else "benign_operating_drift",
        "fault_type": spec.label if spec else "NONE",
        "fault_connection_model": spec.connection if spec else "NONE",
        "faulted_element": candidate.line if candidate else "NONE",
        "faulted_bus": candidate.bus if candidate else "NONE",
        "fault_resistance_ohm": resistance if resistance is not None else "",
        "prefault_load_multiplier": load_multiplier,
        "postevent_load_multiplier": post_load_multiplier,
        "pv_nameplate_penetration": pv_penetration,
        "prefault_pv_irradiance": irradiance,
        "postevent_pv_irradiance": post_irradiance,
        "pv_output_kw_prefault": pv_output_kw,
        "source_mvasc3": source.mvasc3,
        "source_mvasc1": source.mvasc1,
        "fault_current_a": fault_current_a() if is_fault else 0.0,
        "prefault_voltage_min_pu": min(pre_values),
        "prefault_voltage_max_pu": max(pre_values),
        "postevent_voltage_min_pu": min(post_values),
        "postevent_voltage_max_pu": max(post_values),
        "max_absolute_voltage_change_pu": max(
            abs(postevent[node][0] - prefault[node][0]) for node in prefault
        ),
        "canonical_node_count": len(postevent),
    }
    return metadata, measurements


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-line", type=int, default=20)
    parser.add_argument("--healthy-per-topology", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--output-prefix", type=Path, default=PHASE5_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
                        "faulted_element": request.candidate.line if request.candidate else "NONE",
                        "fault_type": request.fault_spec.label if request.fault_spec else "NONE",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            if (scenario_id + 1) % 1000 == 0 or scenario_id + 1 == len(schedule):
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
        "source_cases": [[case.mvasc3, case.mvasc1] for case in SOURCE_CASES],
        "healthy_event_model": "up to +/-3% load drift and +/-0.05 irradiance drift",
        "canonical_node_count": 274,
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
