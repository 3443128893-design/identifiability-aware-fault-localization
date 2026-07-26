"""Compile the pinned IEEE 123-bus feeder and record baseline diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

from opendssdirect import dss


ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "external" / "ieee123" / "IEEE123Master.dss"
OUTPUT = ROOT / "results" / "ieee123_baseline.json"


def check_error(context: str) -> None:
    number = dss.Error.Number()
    if number:
        raise RuntimeError(f"{context}: OpenDSS error {number}: {dss.Error.Description()}")


def main() -> None:
    if not MASTER.exists():
        raise FileNotFoundError("Run scripts/fetch_feeders.py before validation")

    dss(f'compile "{MASTER.resolve()}"')
    check_error("compile")
    dss("set maxcontroliter=30")
    dss("solve")
    check_error("solve")
    if not dss.Solution.Converged():
        raise RuntimeError("IEEE 123-bus baseline did not converge")

    voltages = [value for value in dss.Circuit.AllBusMagPu() if value > 0]
    losses = dss.Circuit.Losses()
    report = {
        "converged": True,
        "dss_version": dss.Basic.Version(),
        "master_file": str(MASTER.relative_to(ROOT)),
        "num_buses": dss.Circuit.NumBuses(),
        "num_nodes": dss.Circuit.NumNodes(),
        "num_voltage_values": len(voltages),
        "voltage_min_pu": min(voltages),
        "voltage_max_pu": max(voltages),
        "active_losses_w": losses[0],
        "reactive_losses_var": losses[1],
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()

