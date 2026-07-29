"""Validate the official IEEE 8500 model and calibrated source strengths."""

from __future__ import annotations

import json
import math
from pathlib import Path

from opendssdirect import dss

from generate_ieee8500_dataset import MASTER, SOURCE_CASES, compile_case
from gridfault.scenarios import FaultSpec, add_fault, solve


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "ieee8500_model_validation.json"


def source_validation() -> list[dict[str, float]]:
    rows = []
    for source in SOURCE_CASES:
        compile_case(source, 1.0)
        dss.Vsources.Name("source")
        source_bus = dss.CktElement.BusNames()[0].split(".")[0]
        source_kv = dss.Vsources.BasekV()
        source_pu = dss.Vsources.PU()
        add_fault(source_bus, FaultSpec("ABCG", (1, 2, 3), "abcg"), 0.0001)
        solve()
        dss.Circuit.SetActiveElement("fault.scenario_fault")
        measured = max(dss.CktElement.CurrentsMagAng()[0::2])
        expected = (
            source_pu
            * source.mvasc3
            * 1e6
            / (math.sqrt(3) * source_kv * 1e3)
        )
        rows.append(
            {
                "mvasc3": source.mvasc3,
                "mvasc1": source.mvasc1,
                "source_base_kv": source_kv,
                "source_pu": source_pu,
                "expected_3ph_current_a": expected,
                "measured_3ph_current_a": measured,
                "relative_error": abs(measured - expected) / expected,
            }
        )
    return rows


def main() -> None:
    compile_case(SOURCE_CASES[1], 1.0)
    voltages = [value for value in dss.Circuit.AllBusMagPu() if value > 1e-8]
    report = {
        "official_master": MASTER.relative_to(ROOT).as_posix(),
        "converged": bool(dss.Solution.Converged()),
        "buses": dss.Circuit.NumBuses(),
        "nodes": dss.Circuit.NumNodes(),
        "lines": len(dss.Lines.AllNames()),
        "loads": len(dss.Loads.AllNames()),
        "transformers": len(dss.Transformers.AllNames()),
        "voltage_min_pu": min(voltages),
        "voltage_max_pu": max(voltages),
        "source_calibration": source_validation(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
