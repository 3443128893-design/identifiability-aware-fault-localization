"""Run a minimal healthy/faulted OpenDSS simulation and save voltages."""

from __future__ import annotations

import csv
from pathlib import Path

from opendssdirect import dss


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "smoke_opendss.csv"


def command(text: str) -> None:
    """Send one command to OpenDSS and surface simulator errors."""
    dss.Text.Command(text)
    if dss.Error.Number():
        raise RuntimeError(f"OpenDSS error {dss.Error.Number()}: {dss.Error.Description()}")


def build_circuit() -> None:
    command("clear")
    command("new circuit.smoke basekv=12.47 pu=1.0 phases=3 bus1=source")
    command("new line.l1 bus1=source bus2=bus2 phases=3 length=1 units=km r1=0.25 x1=0.35 r0=0.75 x0=1.05")
    command("new line.l2 bus1=bus2 bus2=bus3 phases=3 length=1 units=km r1=0.25 x1=0.35 r0=0.75 x0=1.05")
    command("new load.load2 bus1=bus2.1.2.3 phases=3 conn=wye kv=12.47 kw=600 kvar=200")
    command("new load.load3 bus1=bus3.1.2.3 phases=3 conn=wye kv=12.47 kw=900 kvar=300")
    command("set voltagebases=[12.47]")
    command("calcvoltagebases")


def solve_and_collect(case: str) -> list[dict[str, float | str]]:
    command("solve")
    if not dss.Solution.Converged():
        raise RuntimeError(f"OpenDSS did not converge for case={case}")

    rows: list[dict[str, float | str]] = []
    for bus in dss.Circuit.AllBusNames():
        dss.Circuit.SetActiveBus(bus)
        values = dss.Bus.puVmagAngle()
        for phase_index in range(0, len(values), 2):
            rows.append(
                {
                    "case": case,
                    "bus": bus,
                    "terminal_index": phase_index // 2 + 1,
                    "voltage_pu": values[phase_index],
                    "angle_deg": values[phase_index + 1],
                }
            )
    return rows


def main() -> None:
    build_circuit()
    rows = solve_and_collect("healthy")
    command("new fault.f1 bus1=bus3.1 phases=1 r=2")
    rows.extend(solve_and_collect("fault_ag_bus3_r2ohm"))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    healthy_min = min(float(row["voltage_pu"]) for row in rows if row["case"] == "healthy")
    fault_min = min(float(row["voltage_pu"]) for row in rows if row["case"] != "healthy")
    print(f"OpenDSS version: {dss.Basic.Version()}")
    print(f"Healthy minimum voltage: {healthy_min:.4f} pu")
    print(f"Faulted minimum voltage: {fault_min:.4f} pu")
    print(f"Wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()

