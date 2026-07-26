"""Create a paper-ready summary figure for phase-5 development results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "phase5_q1_evidence.png"

LABELS = {
    "random": "Random",
    "mean_degree": "Mean degree",
    "fisher_discriminability": "Fisher only",
    "facility_coverage": "Coverage only",
    "submodular_alpha_0.25": r"Joint $\alpha$=.25",
    "submodular_alpha_0.50": r"Joint $\alpha$=.50",
    "submodular_alpha_0.75": r"Joint $\alpha$=.75",
}
COLORS = {
    "random": "#7f7f7f",
    "mean_degree": "#9467bd",
    "fisher_discriminability": "#d62728",
    "facility_coverage": "#2ca02c",
    "submodular_alpha_0.25": "#0072b2",
    "submodular_alpha_0.50": "#e69f00",
    "submodular_alpha_0.75": "#56b4e9",
}


def main() -> None:
    baseline = pd.read_csv(ROOT / "results" / "phase5_classical_baselines.csv")
    baseline = baseline.loc[baseline["task"] == "faulted_section"]
    repeats = pd.read_csv(ROOT / "results" / "phase5_budget30_repeats.csv")
    clean_robustness = pd.read_csv(
        ROOT / "results" / "phase5_validation_robustness.csv"
    )
    robust_training = pd.read_csv(ROOT / "results" / "phase5_robust_training.csv")

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.4,
            "figure.dpi": 150,
        }
    )
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)

    axis = axes[0, 0]
    for method in LABELS:
        subset = baseline.loc[baseline["placement"] == method].sort_values("budget")
        axis.plot(
            subset["budget"],
            subset["macro_f1"],
            marker="o",
            linewidth=1.6,
            markersize=3.5,
            color=COLORS[method],
            label=LABELS[method],
        )
    axis.set_title("(a) Sensor-budget performance on unseen topology", loc="left")
    axis.set_xlabel("Sensor budget")
    axis.set_ylabel("Localization Macro-F1")
    axis.set_xticks([5, 10, 15, 20, 30])
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(ncol=2, frameon=False)

    axis = axes[0, 1]
    aggregate = repeats.groupby("placement")["macro_f1"].agg(["mean", "std"])
    order = aggregate.sort_values("mean").index.tolist()
    positions = np.arange(len(order))
    axis.barh(
        positions,
        aggregate.loc[order, "mean"],
        xerr=aggregate.loc[order, "std"],
        color=[COLORS[item] for item in order],
        alpha=0.9,
        capsize=2,
    )
    axis.set_yticks(positions, [LABELS[item] for item in order])
    axis.set_xlabel("Localization Macro-F1 (mean ± SD, 5 seeds)")
    axis.set_title("(b) Repeatability at 30 sensors", loc="left")
    axis.grid(axis="x", alpha=0.25, linewidth=0.6)
    axis.set_xlim(0.24, 0.345)

    conditions = [
        "clean",
        "noise_low",
        "noise_medium",
        "noise_high",
        "missing_10",
        "missing_20",
        "missing_30",
        "missing_40",
    ]
    condition_labels = [
        "Clean",
        "Noise L",
        "Noise M",
        "Noise H",
        "Miss 10%",
        "Miss 20%",
        "Miss 30%",
        "Miss 40%",
    ]
    axis = axes[1, 0]
    for frame, label, color, marker in (
        (clean_robustness, "Clean-trained", "#7f7f7f", "o"),
        (robust_training, "Corruption-aware", "#0072b2", "s"),
    ):
        values = (
            frame.loc[frame["task"] == "fault_detection"]
            .groupby("condition")["macro_f1"]
            .mean()
            .reindex(conditions)
        )
        axis.plot(
            np.arange(len(conditions)),
            values,
            marker=marker,
            linewidth=1.8,
            color=color,
            label=label,
        )
    axis.set_xticks(np.arange(len(conditions)), condition_labels, rotation=25, ha="right")
    axis.set_ylabel("Detection Macro-F1")
    axis.set_ylim(0.42, 1.02)
    axis.set_title("(c) Detection robustness", loc="left")
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False)

    axis = axes[1, 1]
    for frame, label, color, marker in (
        (clean_robustness, "Clean-trained", "#7f7f7f", "o"),
        (robust_training, "Corruption-aware", "#0072b2", "s"),
    ):
        values = (
            frame.loc[frame["task"] == "faulted_section"]
            .groupby("condition")["macro_f1"]
            .mean()
            .reindex(conditions)
        )
        axis.plot(
            np.arange(len(conditions)),
            values,
            marker=marker,
            linewidth=1.8,
            color=color,
            label=label,
        )
    axis.set_xticks(np.arange(len(conditions)), condition_labels, rotation=25, ha="right")
    axis.set_ylabel("Localization Macro-F1")
    axis.set_ylim(0.14, 0.35)
    axis.set_title("(d) Localization robustness", loc="left")
    axis.grid(alpha=0.25, linewidth=0.6)
    axis.legend(frameon=False)

    figure.suptitle(
        "Phase 5 development evidence — validation topology only; locked test unused",
        fontsize=11,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
