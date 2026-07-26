"""Generate reproducible healthy and SLG pilot scenarios on IEEE 123-bus."""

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


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "external" / "ieee123" / "IEEE123Master.dss"
DEFAULT_OUTPUT = ROOT / "data" / "interim" / "ieee123_pilot"
PHASE_LABEL = {1: "A", 2: "B", 3: "C"}


@dataclass(frozen=True)
class FaultCandidate:
    line: str
    bus: str
    phases: tuple[int, ...]


def split_bus_spec(bus_spec: str, num_phases: int) -> tuple[str, tuple[int, ...]]:
    parts = bus_spec.lower().split(".")
    bus = parts[0]
    explicit = tuple(int(item) for item in parts[1:] if item.isdigit() and int(item) > 0)
    phases = explicit or tuple(range(1, num_phases + 1))
    return bus, tuple(phase for phase in phases if phase in PHASE_LABEL)


def check_error(context: str) -> None:
    number = dss.Error.Number()
    if number:
        raise RuntimeError(f"{context}: OpenDSS error {number}: {dss.Error.Description()}")


def compile_base(load_multiplier: float) -> None:
    dss(f'compile "{MASTER.resolve()}"')
    check_error("compile")
    dss("set maxcontroliter=30")
    dss(f"set loadmult={load_multiplier:.10f}")


def collect_fault_candidates() -> list[FaultCandidate]:
    candidates: list[FaultCandidate] = []
    index = dss.Lines.First()
    while index:
        line = dss.Lines.Name().lower()
        buses = dss.CktElement.BusNames()
        phases = dss.CktElement.NumPhases()
        enabled = dss.CktElement.Enabled()
        if enabled and len(buses) >= 2 and not line.startswith("sw"):
            bus, phase_nodes = split_bus_spec(buses[1], phases)
            if phase_nodes:
                candidates.append(FaultCandidate(line=line, bus=bus, phases=phase_nodes))
        index = dss.Lines.Next()
    if not candidates:
        raise RuntimeError("No enabled line-end fault candidates were found")
    return candidates


def log_uniform(rng: random.Random, low: float, high: float) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def fault_current_a() -> float:
    if not dss.Circuit.SetActiveElement("fault.pilot_fault"):
        return float("nan")
    values = dss.CktElement.CurrentsMagAng()
    magnitudes = values[0::2]
    return max(magnitudes) if magnitudes else float("nan")


def simulate_sample(
    sample_id: int,
    rng: random.Random,
    healthy_fraction: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    load_multiplier = rng.uniform(0.60, 1.40)
    compile_base(load_multiplier)
    candidates = collect_fault_candidates()
    is_fault = rng.random() >= healthy_fraction
    candidate: FaultCandidate | None = None
    phase: int | None = None
    resistance: float | None = None

    if is_fault:
        candidate = rng.choice(candidates)
        phase = rng.choice(candidate.phases)
        resistance = log_uniform(rng, 0.01, 100.0)
        dss(
            "new fault.pilot_fault "
            f"bus1={candidate.bus}.{phase} phases=1 r={resistance:.12g}"
        )
        check_error("create fault")

    dss("solve")
    check_error("solve")
    if not dss.Solution.Converged():
        raise RuntimeError("OpenDSS solution did not converge")

    node_names = dss.Circuit.AllNodeNames()
    voltage_pu = dss.Circuit.AllBusMagPu()
    voltage_components = dss.Circuit.AllBusVolts()
    if len(node_names) != len(voltage_pu) or len(voltage_components) != 2 * len(node_names):
        raise RuntimeError("OpenDSS node and voltage arrays are inconsistent")

    measurement_rows: list[dict[str, object]] = []
    for index, node_name in enumerate(node_names):
        real = voltage_components[2 * index]
        imag = voltage_components[2 * index + 1]
        measurement_rows.append(
            {
                "sample_id": sample_id,
                "node": node_name.lower(),
                "voltage_pu": voltage_pu[index],
                "voltage_angle_deg": math.degrees(math.atan2(imag, real)),
            }
        )

    positive_voltages = [value for value in voltage_pu if value > 0 and math.isfinite(value)]
    if len(positive_voltages) != len(voltage_pu):
        raise RuntimeError("Encountered a non-positive or non-finite per-unit voltage")

    metadata: dict[str, object] = {
        "sample_id": sample_id,
        "feeder_id": "epri_ieee123_rev4166",
        "topology_id": "base",
        "operating_point_id": f"loadmult_{load_multiplier:.6f}",
        "is_fault": int(is_fault),
        "fault_type": f"{PHASE_LABEL[phase]}G" if phase else "NONE",
        "faulted_element": candidate.line if candidate else "NONE",
        "faulted_bus": candidate.bus if candidate else "NONE",
        "fault_resistance_ohm": resistance if resistance is not None else "",
        "load_multiplier": load_multiplier,
        "fault_current_a": fault_current_a() if is_fault else 0.0,
        "voltage_min_pu": min(positive_voltages),
        "voltage_max_pu": max(positive_voltages),
        "num_nodes": len(node_names),
    }
    return metadata, measurement_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--healthy-fraction", type=float, default=0.20)
    parser.add_argument("--output-prefix", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.samples <= 0:
        raise ValueError("--samples must be positive")
    if not 0.0 <= args.healthy_fraction <= 1.0:
        raise ValueError("--healthy-fraction must be between zero and one")
    if not MASTER.exists():
        raise FileNotFoundError("Run scripts/fetch_feeders.py before generating data")

    output_prefix = args.output_prefix.resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    metadata_rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    measurement_path = output_prefix.with_name(output_prefix.name + "_measurements.csv.gz")

    with gzip.open(measurement_path, "wt", newline="", encoding="utf-8") as handle:
        writer: csv.DictWriter | None = None
        for sample_id in range(args.samples):
            try:
                metadata, measurements = simulate_sample(
                    sample_id=sample_id,
                    rng=rng,
                    healthy_fraction=args.healthy_fraction,
                )
                metadata_rows.append(metadata)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=measurements[0].keys())
                    writer.writeheader()
                writer.writerows(measurements)
            except Exception as exc:  # quality log must retain every failed case
                failures.append(
                    {
                        "sample_id": sample_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
            if (sample_id + 1) % 100 == 0 or sample_id + 1 == args.samples:
                print(
                    f"attempted={sample_id + 1} "
                    f"successful={len(metadata_rows)} failed={len(failures)}"
                )

    metadata_path = output_prefix.with_name(output_prefix.name + "_metadata.csv")
    write_csv(metadata_path, metadata_rows)
    quality = {
        "attempted": args.samples,
        "successful": len(metadata_rows),
        "failed": len(failures),
        "seed": args.seed,
        "healthy_fraction_requested": args.healthy_fraction,
        "scope": "Base-topology healthy and line-end SLG pilot scenarios only",
        "failures": failures,
    }
    quality_path = output_prefix.with_name(output_prefix.name + "_quality.json")
    quality_path.write_text(json.dumps(quality, indent=2), encoding="utf-8")
    print(f"Wrote {metadata_path}")
    print(f"Wrote {measurement_path}")
    print(f"Wrote {quality_path}")
    if failures:
        raise RuntimeError(f"{len(failures)} scenarios failed; inspect {quality_path}")


if __name__ == "__main__":
    main()

