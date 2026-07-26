"""Lock phase-5 topology splits and identify operational/stress scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
OUTPUT = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
SUMMARY = ROOT / "results" / "phase5_split_summary.json"
SPLIT_BY_TOPOLOGY = {
    "base": "train",
    "tie7_open_l51": "train",
    "tie7_open_l45": "train",
    "tie7_open_l36": "train",
    "tie7_open_l68": "validation",
    "tie7_open_l105": "test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, default=METADATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = pd.read_csv(args.metadata)
    manifest = metadata[
        ["scenario_id", "topology_id", "is_fault", "faulted_element"]
    ].copy()
    manifest["split"] = manifest["topology_id"].map(SPLIT_BY_TOPOLOGY)
    manifest["operational_prefault"] = (
        (metadata["prefault_voltage_min_pu"] >= 0.90)
        & (metadata["prefault_voltage_max_pu"] <= 1.10)
    ).astype(int)
    if manifest["split"].isna().any() or manifest["scenario_id"].duplicated().any():
        raise ValueError("Invalid phase-5 split assignment")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.output, index=False)

    summary = {
        "version": "phase5_topology_holdout_v1",
        "counts": manifest["split"].value_counts().sort_index().to_dict(),
        "operational_counts": (
            manifest.loc[manifest["operational_prefault"] == 1, "split"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "stress_counts": (
            manifest.loc[manifest["operational_prefault"] == 0, "split"]
            .value_counts()
            .sort_index()
            .to_dict()
        ),
        "topologies": {
            split: sorted(
                manifest.loc[manifest["split"] == split, "topology_id"].unique()
            )
            for split in ("train", "validation", "test")
        },
        "main_results_filter": "operational_prefault == 1",
        "stress_results_filter": "operational_prefault == 0",
        "test_locked": True,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
