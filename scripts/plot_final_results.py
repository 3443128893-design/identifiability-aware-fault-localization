"""Create the final manuscript evidence figure from frozen result files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PNG = ROOT / "outputs" / "final_q1_evidence.png"
OUTPUT_PDF = ROOT / "outputs" / "final_q1_evidence.pdf"


def main() -> None:
    ieee = json.loads(
        (ROOT / "results" / "phase9_ieee123_locked_summary.json").read_text(
            encoding="utf-8"
        )
    )
    ckt5 = json.loads(
        (ROOT / "results" / "epri_ckt5_external_summary.json").read_text(
            encoding="utf-8"
        )
    )
    ckt7 = json.loads(
        (ROOT / "results" / "epri_ckt7_final_summary.json").read_text(
            encoding="utf-8"
        )
    )
    aggregate = {row["placement"]: row for row in ieee["aggregate"]}
    methods = [
        "Fisher + coverage",
        "Zone LogDet + coverage",
        "Facility coverage",
        "Mean degree",
        "Random",
        "Fisher only",
    ]
    keys = [
        "submodular_alpha_0.25_tau_3",
        "zone_logdet_beta_0.10_tau_8",
        "facility_tau8",
        "mean_degree",
        "random",
        "fisher_discriminability",
    ]
    values = [aggregate[key]["macro_f1_mean"] for key in keys]
    errors = [aggregate[key]["macro_f1_std"] for key in keys]

    colors = ["#2166ac", "#4393c3", "#92c5de", "#bdbdbd", "#d9d9d9", "#969696"]
    fig = plt.figure(figsize=(10.6, 6.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.05, 1.0))
    ax1 = fig.add_subplot(grid[0, :])
    y = np.arange(len(methods))
    ax1.barh(y, values, xerr=errors, color=colors, capsize=2.5, height=0.7)
    ax1.set_yticks(y, methods)
    ax1.invert_yaxis()
    ax1.set_xlim(0.28, 0.38)
    ax1.set_xlabel("Macro-F1")
    ax1.set_title("(a) IEEE 123 locked topology (mean ± SD, 15 repeats)", loc="left")
    for position, (value, error) in enumerate(zip(values, errors)):
        ax1.text(
            value + error + 0.0015,
            position,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )
    ax1.grid(axis="x", alpha=0.25)

    ax2 = fig.add_subplot(grid[1, 0])
    feeder_names = ["Circuit 5", "Circuit 7"]
    zone = [
        ckt5["fixed_placement_test_results"][1]["zone_macro_f1"],
        ckt7["facility_test_results"]["zone_macro_f1"],
    ]
    exact = [
        ckt5["fixed_placement_test_results"][1]["exact_line_macro_f1"],
        ckt7["facility_test_results"]["exact_line_macro_f1"],
    ]
    x = np.arange(2)
    width = 0.35
    ax2.bar(x - width / 2, zone, width, label="Protection zone", color="#2166ac")
    ax2.bar(x + width / 2, exact, width, label="Exact line", color="#b2182b")
    ax2.set_xticks(x, feeder_names)
    ax2.set_ylim(0, 0.58)
    ax2.set_ylabel("Macro-F1")
    ax2.set_title("(b) Task resolution under 10% sensing", loc="left")
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(axis="y", alpha=0.25)
    for index in range(2):
        ax2.text(index - width / 2, zone[index] + 0.015, f"{zone[index]:.3f}", ha="center", fontsize=9)
        ax2.text(index + width / 2, exact[index] + 0.015, f"{exact[index]:.3f}", ha="center", fontsize=9)

    ax3 = fig.add_subplot(grid[1, 1])
    ckt7_values = [
        ckt7["facility_test_results"]["zone_macro_f1"],
        ckt7["rules"]["random_zone_macro_f1_median"],
        ckt7["degree_test_results"]["zone_macro_f1"],
    ]
    labels = ["Facility", "Random\nmedian", "Degree"]
    ax3.bar(labels, ckt7_values, color=["#2166ac", "#bdbdbd", "#969696"])
    ax3.set_ylim(0, 0.58)
    ax3.set_ylabel("Zone Macro-F1")
    ax3.set_title("(c) Circuit 7 topology-only placement", loc="left")
    ax3.grid(axis="y", alpha=0.25)
    for index, value in enumerate(ckt7_values):
        ax3.text(index, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)

    for axis in (ax1, ax2, ax3):
        axis.spines[["top", "right"]].set_visible(False)
    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(OUTPUT_PDF, bbox_inches="tight")
    print(f"Wrote {OUTPUT_PNG}")
    print(f"Wrote {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
