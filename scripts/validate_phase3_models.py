"""Validate source calibration, reconfigured topologies, and PV operating cases."""

from __future__ import annotations

import json
import math
from pathlib import Path

from opendssdirect import dss

from gridfault.scenarios import SourceStrength, TOPOLOGIES, compile_scenario, solve


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "external" / "ieee123" / "IEEE123Master.dss"
OUTPUT = ROOT / "results" / "phase3_model_validation.json"


def fault_current_a() -> float:
    dss.Circuit.SetActiveElement("fault.calibration")
    return max(dss.CktElement.CurrentsMagAng()[0::2])


def validate_sources() -> list[dict[str, float]]:
    rows = []
    for mvasc3, mvasc1 in ((50.0, 35.0), (100.0, 70.0), (200.0, 140.0)):
        source = SourceStrength(mvasc3=mvasc3, mvasc1=mvasc1)
        compile_scenario(
            MASTER,
            source=source,
            topology=TOPOLOGIES["base"],
            load_multiplier=1.0,
            pv_penetration=0.0,
            irradiance=1.0,
        )
        dss("new fault.calibration phases=3 bus1=150.1.2.3 r=0.0001")
        solve()
        measured = fault_current_a()
        expected = mvasc3 * 1e6 / (math.sqrt(3) * 4.16e3)
        rows.append(
            {
                "mvasc3": mvasc3,
                "mvasc1": mvasc1,
                "expected_source_3ph_current_a": expected,
                "measured_source_3ph_current_a": measured,
                "relative_error": abs(measured - expected) / expected,
            }
        )
    return rows


def validate_operating_cases() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    source = SourceStrength()
    for topology_id, topology in TOPOLOGIES.items():
        for load_multiplier, penetration, irradiance in (
            (0.6, 0.0, 1.0),
            (1.0, 0.4, 0.7),
            (1.4, 0.6, 1.0),
        ):
            compile_scenario(
                MASTER,
                source=source,
                topology=topology,
                load_multiplier=load_multiplier,
                pv_penetration=penetration,
                irradiance=irradiance,
            )
            solve()
            voltages = [value for value in dss.Circuit.AllBusMagPu() if value > 1e-8]
            rows.append(
                {
                    "topology_id": topology_id,
                    "load_multiplier": load_multiplier,
                    "pv_penetration": penetration,
                    "irradiance": irradiance,
                    "converged": True,
                    "num_nodes": len(voltages),
                    "voltage_min_pu": min(voltages),
                    "voltage_max_pu": max(voltages),
                }
            )
    return rows


def main() -> None:
    report = {
        "source_calibration": validate_sources(),
        "operating_cases": validate_operating_cases(),
        "pv_model_scope": (
            "PVSystem snapshot operating-point model. This validation does not "
            "claim EMT-accurate inverter fault-current dynamics."
        ),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

