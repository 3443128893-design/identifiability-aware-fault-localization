"""Convert long-form phase-3 measurements to a fixed bus-phase tensor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridfault.scenarios import base_bus


ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "data" / "interim" / "ieee123_phase3_measurements.csv.gz"
OUTPUT = ROOT / "data" / "processed" / "phase4_dense_features.npz"
MANIFEST = ROOT / "results" / "phase4_feature_manifest.json"
FEATURES = (
    "prefault_voltage_pu",
    "postfault_voltage_pu",
    "voltage_change_pu",
    "sin_angle_change",
    "cos_angle_change",
    "availability_mask",
)


def node_phase(node: str) -> int:
    value = int(node.rsplit(".", 1)[1])
    if value not in (1, 2, 3):
        raise ValueError(f"Unexpected phase node: {node}")
    return value


def main() -> None:
    frame = pd.read_csv(MEASUREMENTS)
    frame["bus"] = frame["node"].map(base_bus)
    frame["phase"] = frame["node"].map(node_phase)
    angle_change = (
        frame["postfault_angle_deg"] - frame["prefault_angle_deg"] + 180.0
    ) % 360.0 - 180.0
    frame["sin_angle_change"] = np.sin(np.deg2rad(angle_change))
    frame["cos_angle_change"] = np.cos(np.deg2rad(angle_change))

    scenario_ids = np.sort(frame["scenario_id"].unique()).astype(np.int32)
    buses = np.array(sorted(frame["bus"].unique()), dtype="U16")
    scenario_index = {int(value): index for index, value in enumerate(scenario_ids)}
    bus_index = {str(value): index for index, value in enumerate(buses)}
    tensor = np.zeros(
        (len(scenario_ids), len(buses), 3, len(FEATURES)), dtype=np.float32
    )

    for row in frame.itertuples(index=False):
        sample = scenario_index[int(row.scenario_id)]
        bus = bus_index[str(row.bus)]
        phase = int(row.phase) - 1
        tensor[sample, bus, phase, :] = (
            row.prefault_voltage_pu,
            row.postfault_voltage_pu,
            row.voltage_change_pu,
            row.sin_angle_change,
            row.cos_angle_change,
            1.0,
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT,
        scenario_ids=scenario_ids,
        buses=buses,
        feature_names=np.array(FEATURES, dtype="U32"),
        x=tensor,
    )
    report = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "scenario_count": len(scenario_ids),
        "bus_count": len(buses),
        "phases": 3,
        "feature_names": list(FEATURES),
        "missing_phase_encoding": "all values zero including availability mask",
        "test_labels_or_split_used": False,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {MANIFEST}")


if __name__ == "__main__":
    main()

