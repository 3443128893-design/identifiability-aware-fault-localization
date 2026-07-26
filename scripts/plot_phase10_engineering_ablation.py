"""Plot the electrical-distance ablation and Circuit 7 separability audit."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "work" / "mplconfig_phase10"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "results" / "phase10_electrical_distance_validation.csv"
PAIRWISE = ROOT / "results" / "phase10_identifiability_pairwise.csv"
OUT = ROOT / "outputs" / "figures"
STEM = "figure7_engineering_identifiability"

CHARCOAL = "#2B2B2B"
BLUE = "#0072B2"
TEAL = "#009E73"
AMBER = "#E69F00"
VERMILION = "#D55E00"
GRAY = "#6B7280"
LIGHT_GRAY = "#E5E7EB"


def empirical_cdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values)
    return x, np.arange(1, len(x) + 1) / len(x)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )
    validation = pd.read_csv(VALIDATION)
    localization = validation.loc[validation["task"] == "faulted_section"].copy()
    electrical = localization.loc[
        localization["placement"].str.startswith("electrical_facility")
    ].copy()
    electrical["tau"] = electrical["placement"].str.rsplit("_", n=1).str[-1].astype(float)
    electrical = electrical.sort_values("tau")
    hop = float(
        localization.loc[localization["placement"] == "hop_facility_tau_8", "macro_f1"].iloc[0]
    )

    pairwise = pd.read_csv(PAIRWISE)
    within = pairwise.loc[pairwise["same_zone"], "mahalanobis_delta"].to_numpy()
    cross = pairwise.loc[~pairwise["same_zone"], "mahalanobis_delta"].to_numpy()
    threshold = 2.0
    within_below = float(np.mean(within < threshold))
    cross_below = float(np.mean(cross < threshold))

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.18), constrained_layout=True)

    ax = axes[0]
    ax.plot(
        electrical["tau"],
        electrical["macro_f1"],
        marker="o",
        markerfacecolor="white",
        markeredgewidth=0.9,
        color=BLUE,
        linewidth=1.35,
        label="Electrical distance",
    )
    ax.axhline(hop, color=AMBER, linewidth=1.25, linestyle="--", label="Hop distance, $\\tau=8$")
    selected = float(electrical.loc[electrical["tau"] == 2, "macro_f1"].iloc[0])
    ax.scatter([2], [selected], s=46, facecolors="white", edgecolors=BLUE, linewidths=1.35, zorder=3)
    ax.annotate(
        "development-selected",
        xy=(2, selected),
        xytext=(2.55, selected - 0.0063),
        fontsize=7.0,
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.8},
    )
    ax.set_xlabel("Electrical-kernel scale, $\\tau$")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("(a) Development-only distance ablation", loc="left")
    ax.set_xticks(electrical["tau"])
    ax.grid(axis="y", color=LIGHT_GRAY, linewidth=0.55)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    for values, label, color, line_style in (
        (within, "Within one zone", VERMILION, "--"),
        (cross, "Across zones", TEAL, "-"),
    ):
        x, y = empirical_cdf(values)
        ax.plot(x, y, linewidth=1.45, label=label, color=color, ls=line_style)
    ax.axvline(threshold, color=GRAY, linestyle=":", linewidth=1.1)
    ax.scatter([threshold, threshold], [within_below, cross_below], s=24, facecolor="white", edgecolor=[VERMILION, TEAL], linewidth=1.0, zorder=4)
    ax.text(
        2.18,
        within_below + 0.035,
        f"{within_below:.1%} within-zone pairs below $\\delta=2$",
        fontsize=6.9,
        color=VERMILION,
    )
    ax.text(
        2.18,
        0.085,
        f"{cross_below:.1%} cross-zone pairs below $\\delta=2$",
        fontsize=6.9,
        color=TEAL,
    )
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training-only Mahalanobis separation, $\\delta$")
    ax.set_ylabel("Empirical cumulative fraction")
    ax.set_title("(b) Circuit 7 line-pair distinguishability", loc="left")
    ax.grid(color=LIGHT_GRAY, linewidth=0.5)
    ax.text(6.05, 0.965, "Within one zone", color=VERMILION, fontsize=7.0, ha="center")
    ax.text(6.05, 0.765, "Across zones", color=TEAL, fontsize=7.0, ha="center")
    ax.text(
        2.07,
        0.79,
        "$\\delta=2$ audit threshold",
        color=GRAY,
        fontsize=6.8,
        rotation=90,
        ha="left",
        va="center",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{STEM}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{STEM}.pdf", facecolor="white")
    fig.savefig(OUT / f"{STEM}.svg", facecolor="white")
    plt.close(fig)
    print(f"Wrote journal figure masters to {OUT}")


if __name__ == "__main__":
    main()
