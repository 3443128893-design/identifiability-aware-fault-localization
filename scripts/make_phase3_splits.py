"""Create topology-grouped scenario split manifests for the phase-3 dataset."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data" / "interim" / "ieee123_phase3_metadata.csv"
OUTPUT = ROOT / "data" / "processed" / "phase3_split_manifest.csv"
SUMMARY = ROOT / "results" / "phase3_split_summary.json"
SPLIT_BY_TOPOLOGY = {
    "base": "train",
    "tie7_open_l51": "train",
    "tie7_open_l45": "train",
    "tie7_open_l36": "train",
    "tie7_open_l68": "validation",
    "tie7_open_l105": "test",
}


def main() -> None:
    metadata = pd.read_csv(METADATA)
    unknown = set(metadata["topology_id"]) - set(SPLIT_BY_TOPOLOGY)
    if unknown:
        raise ValueError(f"Unassigned topologies: {sorted(unknown)}")
    manifest = metadata[["scenario_id", "topology_id", "is_fault", "faulted_element"]].copy()
    manifest["split"] = manifest["topology_id"].map(SPLIT_BY_TOPOLOGY)
    if manifest["scenario_id"].duplicated().any():
        raise ValueError("Scenario IDs are not unique")
    if manifest["split"].isna().any():
        raise ValueError("Some scenarios have no split")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(OUTPUT, index=False)
    cross_table = pd.crosstab(manifest["split"], manifest["is_fault"])
    summary = {
        "split_version": "phase3_topology_holdout_v1",
        "counts": manifest["split"].value_counts().sort_index().to_dict(),
        "fault_counts": {
            split: {str(label): int(count) for label, count in row.items()}
            for split, row in cross_table.to_dict(orient="index").items()
        },
        "topologies": {
            split: sorted(
                manifest.loc[manifest["split"] == split, "topology_id"].unique()
            )
            for split in ("train", "validation", "test")
        },
        "test_locked": True,
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()

