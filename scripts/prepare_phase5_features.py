"""Convert phase-5 long-form measurements to a fixed dense tensor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridfault.scenarios import base_bus


ROOT = Path(__file__).resolve().parents[1]
MEASUREMENTS = ROOT / "data" / "interim" / "ieee123_phase5_measurements.csv.gz"
OUTPUT = ROOT / "data" / "processed" / "phase5_dense_features.npz"
MANIFEST = ROOT / "results" / "phase5_feature_manifest.json"
FEATURES = (
    "prefault_voltage_pu",
    "postevent_voltage_pu",
    "voltage_change_pu",
    "sin_angle_change",
    "cos_angle_change",
    "availability_mask",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--measurements", type=Path, default=MEASUREMENTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--dataset-version", default="ieee123_phase5_robust_v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.measurements)
    frame["bus"] = frame["node"].map(base_bus)
    frame["phase"] = frame["node"].str.rsplit(".", n=1).str[1].astype(np.int8)
    frame["sin_angle_change"] = np.sin(np.deg2rad(frame["angle_change_deg"]))
    frame["cos_angle_change"] = np.cos(np.deg2rad(frame["angle_change_deg"]))

    scenario_ids = np.sort(frame["scenario_id"].unique()).astype(np.int32)
    buses = np.array(sorted(frame["bus"].unique()), dtype="U16")
    scenario_lookup = pd.Series(np.arange(len(scenario_ids)), index=scenario_ids)
    bus_lookup = pd.Series(np.arange(len(buses)), index=buses)
    scenario_index = frame["scenario_id"].map(scenario_lookup).to_numpy(dtype=np.int32)
    bus_index = frame["bus"].map(bus_lookup).to_numpy(dtype=np.int16)
    phase_index = frame["phase"].to_numpy(dtype=np.int8) - 1

    tensor = np.zeros(
        (len(scenario_ids), len(buses), 3, len(FEATURES)), dtype=np.float32
    )
    source_columns = (
        "prefault_voltage_pu",
        "postevent_voltage_pu",
        "voltage_change_pu",
        "sin_angle_change",
        "cos_angle_change",
    )
    for feature_index, column in enumerate(source_columns):
        tensor[scenario_index, bus_index, phase_index, feature_index] = frame[
            column
        ].to_numpy(dtype=np.float32)
    tensor[scenario_index, bus_index, phase_index, 5] = 1.0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        scenario_ids=scenario_ids,
        buses=buses,
        feature_names=np.array(FEATURES, dtype="U32"),
        x=tensor,
    )
    report = {
        "dataset_version": args.dataset_version,
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "feature_names": list(FEATURES),
        "test_labels_or_split_used": False,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
