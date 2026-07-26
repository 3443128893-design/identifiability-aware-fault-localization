"""Summarize validation results across independently simulated phase-5 datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_CSV = ROOT / "results" / "phase5_independent_seed_summary.csv"
OUTPUT_JSON = ROOT / "results" / "phase5_independent_seed_summary.json"


def localization(path: Path, budget: int = 30) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame.loc[
        (frame["task"] == "faulted_section") & (frame["budget"] == budget)
    ].copy()


def main() -> None:
    rows: list[pd.DataFrame] = []
    for seed, path in (
        (20260713, ROOT / "results" / "phase5_classical_baselines.csv"),
        (20260714, ROOT / "results" / "phase5_seed2_replication.csv"),
        (20260715, ROOT / "results" / "phase5_seed3_replication.csv"),
    ):
        frame = localization(path)
        frame = frame.loc[
            frame["placement"].isin(
                ["random", "fisher_discriminability", "facility_coverage"]
            )
        ]
        frame["simulation_seed"] = seed
        rows.append(frame)
    for seed, path in (
        (20260713, ROOT / "results" / "phase5_tau_sensitivity.csv"),
        (20260714, ROOT / "results" / "phase5_seed2_tau8.csv"),
        (20260715, ROOT / "results" / "phase5_seed3_tau8.csv"),
    ):
        frame = localization(path)
        frame = frame.loc[frame["placement"] == "submodular_tau_8"]
        frame["placement"] = "frozen_joint_alpha_0.25_tau_8"
        frame["simulation_seed"] = seed
        rows.append(frame)
    combined = pd.concat(rows, ignore_index=True)
    combined.to_csv(OUTPUT_CSV, index=False)
    aggregate = (
        combined.groupby("placement")[["accuracy", "macro_f1", "top3_accuracy"]]
        .agg(["mean", "std", "min", "max"])
        .round(6)
    )
    pivot = combined.pivot(
        index="simulation_seed", columns="placement", values="macro_f1"
    )
    selected = pivot["frozen_joint_alpha_0.25_tau_8"]
    differences = {
        baseline: {
            "per_seed": (selected - pivot[baseline]).round(6).tolist(),
            "mean": float((selected - pivot[baseline]).mean()),
        }
        for baseline in (
            "facility_coverage",
            "random",
            "fisher_discriminability",
        )
    }
    records = aggregate.copy()
    records.columns = ["_".join(column) for column in records.columns]
    report = {
        "independent_simulation_seeds": [20260713, 20260714, 20260715],
        "validation_topology": "tie7_open_l68",
        "test_topology_used": False,
        "descriptive_only": (
            "Three independent datasets are insufficient for a high-power "
            "hypothesis test; paired scenario bootstrap is reserved for the frozen test."
        ),
        "aggregate": records.reset_index().to_dict(orient="records"),
        "selected_minus_baseline_macro_f1": differences,
    }
    OUTPUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(aggregate.to_string())
    print(json.dumps(differences, indent=2))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
