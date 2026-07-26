"""Shared OpenDSS scenario definitions for the IEEE 123-bus experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from opendssdirect import dss


PHASE_LABEL = {1: "A", 2: "B", 3: "C"}
BASE_LOAD_KW = 3490.0
PV_BUSES = ("35", "60", "76", "101")


@dataclass(frozen=True)
class SourceStrength:
    mvasc3: float = 100.0
    mvasc1: float = 70.0
    x1r1: float = 10.0
    x0r0: float = 3.0


@dataclass(frozen=True)
class Topology:
    topology_id: str
    closed_tie: str | None = None
    opened_line: str | None = None


@dataclass(frozen=True)
class FaultCandidate:
    line: str
    bus: str
    phases: tuple[int, ...]


@dataclass(frozen=True)
class FaultSpec:
    label: str
    phases: tuple[int, ...]
    connection: str


TOPOLOGIES = {
    "base": Topology("base"),
    "tie7_open_l51": Topology("tie7_open_l51", "sw7", "l51"),
    "tie7_open_l45": Topology("tie7_open_l45", "sw7", "l45"),
    "tie7_open_l36": Topology("tie7_open_l36", "sw7", "l36"),
    "tie7_open_l68": Topology("tie7_open_l68", "sw7", "l68"),
    "tie7_open_l105": Topology("tie7_open_l105", "sw7", "l105"),
}


def check_error(context: str) -> None:
    number = dss.Error.Number()
    if number:
        raise RuntimeError(f"{context}: OpenDSS error {number}: {dss.Error.Description()}")


def base_bus(bus_spec: str) -> str:
    return bus_spec.lower().split(".")[0]


def split_bus_spec(bus_spec: str, num_phases: int) -> tuple[str, tuple[int, ...]]:
    parts = bus_spec.lower().split(".")
    bus = parts[0]
    explicit = tuple(int(item) for item in parts[1:] if item.isdigit() and int(item) > 0)
    phases = explicit or tuple(range(1, num_phases + 1))
    return bus, tuple(phase for phase in phases if phase in PHASE_LABEL)


def compile_scenario(
    master: Path,
    *,
    source: SourceStrength,
    topology: Topology,
    load_multiplier: float,
    pv_penetration: float,
    irradiance: float,
) -> None:
    dss(f'compile "{master.resolve()}"')
    check_error("compile")
    dss(
        "edit vsource.source "
        f"mvasc3={source.mvasc3} mvasc1={source.mvasc1} "
        f"x1r1={source.x1r1} x0r0={source.x0r0}"
    )
    check_error("source calibration")
    apply_topology(topology)
    dss("set maxcontroliter=50")
    dss(f"set loadmult={load_multiplier:.12g}")
    add_pv(pv_penetration=pv_penetration, irradiance=irradiance)


def apply_topology(topology: Topology) -> None:
    if topology.closed_tie == "sw7":
        dss("edit line.sw7 bus2=300.1.2.3")
        check_error(f"close tie for {topology.topology_id}")
    if topology.opened_line:
        dss(f"disable line.{topology.opened_line}")
        check_error(f"open line for {topology.topology_id}")


def add_pv(*, pv_penetration: float, irradiance: float) -> None:
    if pv_penetration <= 0:
        return
    total_nameplate_kw = BASE_LOAD_KW * pv_penetration
    site_pmpp_kw = total_nameplate_kw / len(PV_BUSES)
    site_kva = 1.10 * site_pmpp_kw
    for bus in PV_BUSES:
        dss(
            f"new pvsystem.pv_{bus} phases=3 bus1={bus}.1.2.3 "
            f"kv=4.16 conn=delta kva={site_kva:.12g} pmpp={site_pmpp_kw:.12g} "
            f"irradiance={irradiance:.12g} pf=1 model=1 vminpu=0.50 "
            "%cutin=0 %cutout=0"
        )
        check_error(f"add PV at bus {bus}")


def collect_fault_candidates() -> list[FaultCandidate]:
    candidates: list[FaultCandidate] = []
    index = dss.Lines.First()
    while index:
        line = dss.Lines.Name().lower()
        buses = dss.CktElement.BusNames()
        enabled = dss.CktElement.Enabled()
        if enabled and len(buses) >= 2 and not line.startswith("sw"):
            bus, phase_nodes = split_bus_spec(buses[1], dss.CktElement.NumPhases())
            if phase_nodes and "_open" not in bus:
                candidates.append(FaultCandidate(line=line, bus=bus, phases=phase_nodes))
        index = dss.Lines.Next()
    return candidates


def allowed_fault_specs(candidate: FaultCandidate) -> list[FaultSpec]:
    specs = [
        FaultSpec(f"{PHASE_LABEL[phase]}G", (phase,), "slg")
        for phase in candidate.phases
    ]
    for first_index, first in enumerate(candidate.phases):
        for second in candidate.phases[first_index + 1 :]:
            pair = (first, second)
            label = f"{PHASE_LABEL[first]}{PHASE_LABEL[second]}"
            specs.append(FaultSpec(label, pair, "ll"))
            specs.append(FaultSpec(label + "G", pair, "llg"))
    if set(candidate.phases) == {1, 2, 3}:
        specs.append(FaultSpec("ABCG", (1, 2, 3), "abcg"))
    return specs


def add_fault(bus: str, spec: FaultSpec, resistance_ohm: float) -> None:
    phase_text = ".".join(str(phase) for phase in spec.phases)
    if spec.connection == "slg":
        command = (
            f"new fault.scenario_fault phases=1 bus1={bus}.{phase_text} "
            f"r={resistance_ohm:.12g}"
        )
    elif spec.connection == "ll":
        command = (
            f"new fault.scenario_fault phases=1 bus1={bus}.{spec.phases[0]} "
            f"bus2={bus}.{spec.phases[1]} r={resistance_ohm:.12g}"
        )
    elif spec.connection == "llg":
        command = (
            f"new fault.scenario_fault phases=2 bus1={bus}.{phase_text} "
            f"r={resistance_ohm:.12g}"
        )
    elif spec.connection == "abcg":
        command = (
            f"new fault.scenario_fault phases=3 bus1={bus}.1.2.3 "
            f"r={resistance_ohm:.12g}"
        )
    else:
        raise ValueError(f"Unknown fault connection: {spec.connection}")
    dss(command)
    check_error(f"add {spec.label} fault")


def solve() -> None:
    dss("solve")
    check_error("solve")
    if not dss.Solution.Converged():
        raise RuntimeError("OpenDSS solution did not converge")

