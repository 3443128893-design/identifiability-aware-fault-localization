"""Create the phase-4 validation budget curve for the classical baseline."""

from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "work" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


INPUT = ROOT / "results" / "phase4_classical_baselines.csv"
OUTPUT = ROOT / "outputs" / "phase4_rf_budget_curve.png"
LABELS = {
    "random": "Random",
    "mean_degree": "Mean degree",
    "train_voltage_sensitivity": "Voltage sensitivity",
    "multi_topology_coverage": "Multi-topology coverage",
    "hybrid_alpha_0.5": "Hybrid (alpha=0.5)",
}


def main() -> None:
    frame = pd.read_csv(INPUT)
    frame = frame.loc[
        (frame["task"] == "faulted_section")
        & (frame["model"] == "random_forest")
    ]
    figure, axis = plt.subplots(figsize=(8.2, 5.2))
    for method, group in frame.groupby("placement", sort=False):
        group = group.sort_values("budget")
        axis.plot(
            group["budget"],
            group["macro_f1"],
            marker="o",
            linewidth=2,
            label=LABELS[method],
        )
    axis.set_xlabel("Sensor budget")
    axis.set_ylabel("Validation macro-F1")
    axis.set_title("Faulted-section identification on an unseen topology")
    axis.set_xticks(sorted(frame["budget"].unique()))
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
