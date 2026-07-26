"""Generate a scalable IEEE 8500-node external-validation dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from opendssdirect import dss

from gridfault.scenarios import (
    FaultCandidate,
    FaultSpec,
    SourceStrength,
    add_fault,
    allowed_fault_specs,
    check_error,
    solve,
    split_bus_spec,
)


ROOT = Path(__file__).resolve().parents[1]
MASTER = (ROOT / "data" / "external" / "ieee8500" / "Master.dss").resolve()
OUTPUT_PREFIX = ROOT / "data" / "processed" / "ieee8500_external"
FEATURE_NAMES = (
    "prefault_voltage_pu",
    "postevent_voltage_pu",
    "voltage_change_pu",
    "sin_angle_change",
    "cos_angle_change",
    "availability_mask",
)
SOURCE_CASES = (
    SourceStrength(mvasc3=200.0, mvasc1=140.0),
    SourceStrength(mvasc3=500.0, mvasc1=350.0),
    SourceStrength(mvasc3=1000.0, mvasc1=700.0),
)
RESISTANCE_BINS = ((0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 100.0))


@dataclass(frozen=True)
class Request:
    candidate: FaultCandidate | None
    fault_spec: FaultSpec | None
    resistance_bin: tuple[float, float] | None
    repeat_index: int
    split: str


def compile_case(source: SourceStrength, load_multiplier: float) -> None:
    dss(f'compile "{MASTER}"')
    check_error("compile IEEE 8500")
    dss(
        "edit vsource.source "
        f"mvasc3={source.mvasc3} mvasc1={source.mvasc1} "
        f"x1r1={source.x1r1} x0r0={source.x0r0}"
    )
    check_error("calibrate IEEE 8500 source")
    dss("set maxiterations=100 maxcontroliter=100")
    dss(f"set loadmult={load_multiplier:.12g}")
    solve()


def primary_candidates(max_lines: int | None = None) -> tuple[list[FaultCandidate], list[str]]:
    compile_case(SOURCE_CASES[1], 1.0)
    candidates: list[FaultCandidate] = []
    buses: set[str] = set()
    for line in dss.Lines.AllNames():
        dss.Lines.Name(line)
        terminal_buses = dss.CktElement.BusNames()
        if not dss.CktElement.Enabled() or dss.CktElement.NumPhases() != 3:
            continue
        first_bus, first_phases = split_bus_spec(terminal_buses[0], 3)
        second_bus, second_phases = split_bus_spec(terminal_buses[1], 3)
        dss.Circuit.SetActiveBus(first_bus)
        if dss.Bus.kVBase() < 7.0:
            continue
        phases = tuple(sorted(set(first_phases) & set(second_phases)))
        if phases != (1, 2, 3):
            continue
        candidates.append(FaultCandidate(line=line.lower(), bus=second_bus, phases=phases))
        buses.update((first_bus, second_bus))
    candidates.sort(key=lambda item: item.line)
    if max_lines is not None:
        candidates = candidates[:max_lines]
        buses = {candidate.bus for candidate in candidates}
        for candidate in candidates:
            dss.Lines.Name(candidate.line)
            buses.update(split_bus_spec(bus, 3)[0] for bus in dss.CktElement.BusNames())
    return candidates, sorted(buses)


def split_for_repeat(repeat_index: int, samples_per_line: int) -> str:
    train_end = max(1, round(2 * samples_per_line / 3))
    validation_end = train_end + max(1, (samples_per_line - train_end) // 2)
    if repeat_index < train_end:
        return "train"
    if repeat_index < validation_end:
        return "validation"
    return "test"


def make_schedule(
    candidates: list[FaultCandidate],
    samples_per_line: int,
    healthy_count: int,
) -> list[Request]:
    schedule: list[Request] = []
    for candidate_index, candidate in enumerate(candidates):
        specs = allowed_fault_specs(candidate)
        for repeat in range(samples_per_line):
            schedule.append(
                Request(
                    candidate=candidate,
                    fault_spec=specs[(candidate_index + repeat) % len(specs)],
                    resistance_bin=RESISTANCE_BINS[(candidate_index + repeat) % 4],
                    repeat_index=repeat,
                    split=split_for_repeat(repeat, samples_per_line),
                )
            )
    healthy_train = round(2 * healthy_count / 3)
    healthy_validation = (healthy_count - healthy_train) // 2
    for repeat in range(healthy_count):
        split = (
            "train"
            if repeat < healthy_train
            else "validation"
            if repeat < healthy_train + healthy_validation
            else "test"
        )
        schedule.append(Request(None, None, None, repeat, split))
    return schedule


def log_uniform(rng: random.Random, bounds: tuple[float, float]) -> float:
    return math.exp(rng.uniform(math.log(bounds[0]), math.log(bounds[1])))


def voltage_state(buses: list[str]) -> np.ndarray:
    index = {bus: position for position, bus in enumerate(buses)}
    state = np.zeros((len(buses), 3, 3), dtype=np.float32)
    names = dss.Circuit.AllNodeNames()
    magnitudes = dss.Circuit.AllBusMagPu()
    components = dss.Circuit.AllBusVolts()
    if len(names) != len(magnitudes) or len(components) != 2 * len(names):
        raise RuntimeError("Inconsistent IEEE 8500 voltage arrays")
    for node_index, raw_name in enumerate(names):
        parts = raw_name.lower().split(".")
        if len(parts) < 2 or parts[0] not in index:
            continue
        try:
            phase = int(parts[-1])
        except ValueError:
            continue
        if phase not in (1, 2, 3):
            continue
        real = components[2 * node_index]
        imag = components[2 * node_index + 1]
        state[index[parts[0]], phase - 1] = (
            magnitudes[node_index],
            math.degrees(math.atan2(imag, real)),
            1.0,
        )
    return state


def fault_current_a() -> float:
    if not dss.Circuit.SetActiveElement("fault.scenario_fault"):
        return float("nan")
    currents = dss.CktElement.CurrentsMagAng()[0::2]
    return max(currents) if currents else float("nan")


def scenario_features(prefault: np.ndarray, postevent: np.ndarray) -> np.ndarray:
    available = prefault[..., 2] * postevent[..., 2]
    angle_change = (postevent[..., 1] - prefault[..., 1] + 180.0) % 360.0 - 180.0
    features = np.zeros((*prefault.shape[:2], len(FEATURE_NAMES)), dtype=np.float32)
    features[..., 0] = prefault[..., 0] * available
    features[..., 1] = postevent[..., 0] * available
    features[..., 2] = (postevent[..., 0] - prefault[..., 0]) * available
    features[..., 3] = np.sin(np.deg2rad(angle_change)) * available
    features[..., 4] = np.cos(np.deg2rad(angle_change)) * available
    features[..., 5] = available
    return features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-per-line", type=int, default=12)
    parser.add_argument("--healthy-count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--max-lines", type=int)
    parser.add_argument("--output-prefix", type=Path, default=OUTPUT_PREFIX)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples_per_line < 3:
        raise ValueError("At least three samples per line are needed for train/val/test")
    output_prefix = args.output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    candidates, buses = primary_candidates(args.max_lines)
    schedule = make_schedule(candidates, args.samples_per_line, args.healthy_count)
    rng = random.Random(args.seed)
    rng.shuffle(schedule)
    feature_path = output_prefix.with_name(output_prefix.name + "_features.npy")
    features = np.lib.format.open_memmap(
        feature_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(schedule), len(buses), 3, len(FEATURE_NAMES)),
    )
    metadata_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    started = time.perf_counter()
    for scenario_id, request in enumerate(schedule):
        source = rng.choice(SOURCE_CASES)
        load_multiplier = rng.uniform(0.70, 1.30)
        try:
            compile_case(source, load_multiplier)
            prefault = voltage_state(buses)
            is_fault = request.candidate is not None
            resistance: float | None = None
            post_load_multiplier = load_multiplier
            if is_fault:
                resistance = log_uniform(rng, request.resistance_bin)
                dss("set controlmode=off")
                add_fault(request.candidate.bus, request.fault_spec, resistance)
                solve()
            else:
                post_load_multiplier = max(
                    0.70,
                    min(1.30, load_multiplier * (1.0 + rng.uniform(-0.03, 0.03))),
                )
                compile_case(source, post_load_multiplier)
            postevent = voltage_state(buses)
            features[scenario_id] = scenario_features(prefault, postevent)
            change = np.abs(features[scenario_id, ..., 2])
            available = features[scenario_id, ..., 5] > 0
            metadata_rows.append(
                {
                    "scenario_id": scenario_id,
                    "dataset_version": "ieee8500_external_v1",
                    "split": request.split,
                    "repeat_index": request.repeat_index,
                    "is_fault": int(is_fault),
                    "fault_type": request.fault_spec.label if is_fault else "NONE",
                    "fault_connection_model": (
                        request.fault_spec.connection if is_fault else "NONE"
                    ),
                    "faulted_element": (
                        request.candidate.line if is_fault else "NONE"
                    ),
                    "faulted_bus": request.candidate.bus if is_fault else "NONE",
                    "fault_resistance_ohm": resistance if is_fault else "",
                    "prefault_load_multiplier": load_multiplier,
                    "postevent_load_multiplier": post_load_multiplier,
                    "source_mvasc3": source.mvasc3,
                    "source_mvasc1": source.mvasc1,
                    "fault_current_a": fault_current_a() if is_fault else 0.0,
                    "max_absolute_voltage_change_pu": float(change[available].max()),
                    "candidate_bus_count": len(buses),
                }
            )
        except Exception as exc:
            features[scenario_id] = np.nan
            failures.append(
                {
                    "scenario_id": scenario_id,
                    "faulted_element": (
                        request.candidate.line if request.candidate else "NONE"
                    ),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        if (scenario_id + 1) % 250 == 0 or scenario_id + 1 == len(schedule):
            print(
                f"attempted={scenario_id + 1}/{len(schedule)} "
                f"successful={len(metadata_rows)} failed={len(failures)}",
                flush=True,
            )
    features.flush()

    metadata_path = output_prefix.with_name(output_prefix.name + "_metadata.csv")
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    buses_path = output_prefix.with_name(output_prefix.name + "_buses.json")
    buses_path.write_text(json.dumps(buses, indent=2), encoding="utf-8")
    quality = {
        "dataset_version": "ieee8500_external_v1",
        "seed": args.seed,
        "candidate_lines": len(candidates),
        "candidate_buses": len(buses),
        "attempted": len(schedule),
        "successful": len(metadata_rows),
        "failed": len(failures),
        "samples_per_line": args.samples_per_line,
        "healthy_count": args.healthy_count,
        "shape": list(features.shape),
        "feature_names": list(FEATURE_NAMES),
        "elapsed_seconds": time.perf_counter() - started,
        "scope": "Balanced-load IEEE 8500 model; no DER added in external validation",
        "failures": failures,
    }
    quality_path = output_prefix.with_name(output_prefix.name + "_quality.json")
    quality_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(json.dumps(quality, indent=2))
    print(f"Wrote {feature_path}")
    print(f"Wrote {metadata_path}")
    print(f"Wrote {buses_path}")
    print(f"Wrote {quality_path}")
    if failures:
        raise RuntimeError(f"{len(failures)} scenarios failed")


if __name__ == "__main__":
    main()
