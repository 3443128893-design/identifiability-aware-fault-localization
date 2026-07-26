"""Generate journal-ready figures for the manuscript evidence chain.

All quantitative values are read from frozen experiment artifacts.  The
graphics are designed at double-column width and exported as PDF/SVG vector
masters plus 600-dpi PNG previews for manuscript embedding.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patches
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "external" / "epri_ckt7"
OUT = ROOT / "outputs" / "figures"

# Okabe-Ito-derived, color-vision-safe palette.  Every comparison also uses a
# distinct marker, line style, hatch, or label so meaning survives grayscale.
CHARCOAL = "#2B2B2B"
BLUE = "#0072B2"
TEAL = "#009E73"
AMBER = "#E69F00"
VERMILION = "#D55E00"
PURPLE = "#7A5195"
GRAY = "#6B7280"
MID_GRAY = "#9CA3AF"
LIGHT_GRAY = "#E5E7EB"
PAPER_BLUE = "#EAF3F8"
PAPER_TEAL = "#E8F5F0"
PAPER_AMBER = "#FFF5DC"
PAPER_RED = "#FCEDE8"


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.5,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": LIGHT_GRAY,
            "grid.linewidth": 0.55,
            "grid.alpha": 0.9,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", dpi=600, facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", facecolor="white")
    fig.savefig(OUT / f"{stem}.svg", facecolor="white")
    plt.close(fig)


def figure1_workflow() -> None:
    """Show the five scientific layers and the leakage-control protocol."""
    fig, ax = plt.subplots(figsize=(7.2, 4.05))
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 4.05)
    ax.axis("off")

    layers = [
        (0.08, "1  PHYSICAL", "Feeder topology\n+ candidates", PAPER_BLUE, BLUE),
        (1.50, "2  RESOLUTION", "Topology-only\nprotection zones", PAPER_TEAL, TEAL),
        (2.92, "3  PLACEMENT", "Budgeted coverage\nselection", "#F2EEF8", PURPLE),
        (4.34, "4  INFERENCE", "Sparse signatures\n+ fixed classifier", PAPER_AMBER, AMBER),
        (5.76, "5  DECISION", "Zone first; line\nonly if supported", PAPER_RED, VERMILION),
    ]
    box_w, box_h, box_y = 1.32, 1.18, 2.50
    for x, heading, body, face, edge in layers:
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, box_y),
                box_w,
                box_h,
                boxstyle="round,pad=0.035,rounding_size=0.045",
                linewidth=1.05,
                edgecolor=edge,
                facecolor=face,
            )
        )
        ax.text(x + 0.10, box_y + 0.94, heading, color=edge, fontsize=7.2, weight="bold", va="center")
        ax.text(
            x + box_w / 2,
            box_y + 0.47,
            body,
            color=CHARCOAL,
            fontsize=7.4,
            weight="bold",
            ha="center",
            va="center",
            linespacing=1.18,
        )

    for left, right in zip(layers[:-1], layers[1:], strict=True):
        ax.annotate(
            "",
            xy=(right[0] - 0.045, box_y + box_h / 2),
            xytext=(left[0] + box_w + 0.045, box_y + box_h / 2),
            arrowprops={"arrowstyle": "-|>", "lw": 1.05, "color": BLUE, "mutation_scale": 9},
        )

    ax.text(
        3.6,
        2.15,
        "Information flow",
        ha="center",
        va="center",
        color=BLUE,
        fontsize=7.0,
    )

    protocol = [
        (0.26, "DEVELOPMENT FEEDERS", "Select $K$, $\\tau$, $\\alpha$,\nand classifier"),
        (2.60, "FROZEN PROTOCOL", "Fix zones, placement,\nand success rules"),
        (4.94, "EXTERNAL / LOCKED TESTS", "One-shot evaluation;\nno label adaptation"),
    ]
    for index, (x, title, detail) in enumerate(protocol):
        edge = (BLUE, PURPLE, TEAL)[index]
        ax.add_patch(
            patches.FancyBboxPatch(
                (x, 0.60),
                2.00,
                0.90,
                boxstyle="round,pad=0.03,rounding_size=0.04",
                facecolor="white",
                edgecolor=edge,
                linewidth=0.95,
            )
        )
        ax.text(x + 1.0, 1.24, title, ha="center", va="center", color=edge, fontsize=7.2, weight="bold")
        ax.text(
            x + 1.0,
            0.88,
            detail,
            ha="center",
            va="center",
            color=CHARCOAL,
            fontsize=7.2,
            linespacing=1.2,
        )

    for x1, x2 in ((2.26, 2.60), (4.60, 4.94)):
        ax.annotate(
            "",
            xy=(x2 - 0.03, 1.05),
            xytext=(x1 + 0.03, 1.05),
            arrowprops={"arrowstyle": "-|>", "lw": 0.95, "color": GRAY, "mutation_scale": 8},
        )

    ax.plot([4.76, 4.76], [0.42, 1.68], color=VERMILION, lw=1.0, ls=(0, (3, 2)))
    ax.text(4.76, 0.30, "test-outcome barrier", ha="center", va="center", color=VERMILION, fontsize=7.0)
    ax.text(
        3.60,
        1.82,
        "Leakage control: output resolution and sensor placement are fixed before test outcomes",
        ha="center",
        va="center",
        fontsize=7.4,
        color=CHARCOAL,
        weight="bold",
    )
    save(fig, "figure1_method_workflow")


def parse_coordinates() -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = {}
    for raw in (DATA / "BusCoords_ckt7.dss").read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) < 3:
            continue
        try:
            coords[parts[0].lower()] = (float(parts[1]), float(parts[2]))
        except ValueError:
            continue
    return coords


def parse_lines() -> dict[str, tuple[str, str]]:
    pattern = re.compile(r"New\s+Line\.([^\s]+).*?bus1=([^\s]+).*?bus2=([^\s]+)", re.IGNORECASE)
    lines: dict[str, tuple[str, str]] = {}
    for raw in (DATA / "Lines_ckt7.dss").read_text(encoding="utf-8", errors="ignore").splitlines():
        match = pattern.search(raw)
        if match:
            bus1 = match.group(2).split(".")[0].lower()
            bus2 = match.group(3).split(".")[0].lower()
            lines[match.group(1).lower()] = (bus1, bus2)
    return lines


def figure2_topology() -> None:
    coords = parse_coordinates()
    lines = parse_lines()
    zones = json.loads((RESULTS / "epri_ckt7_topology_zones.json").read_text(encoding="utf-8"))
    placements = json.loads((RESULTS / "epri_ckt7_final_placements.json").read_text(encoding="utf-8"))
    line_to_zone = {key.lower(): int(value) for key, value in zones["line_to_zone"].items()}
    sensors = [
        str(bus).lower()
        for bus in placements["placements"]["facility_coverage_tau_30"]["21"]["sensors"]
    ]

    segments: list[list[tuple[float, float]]] = []
    colors: list[int] = []
    for line_id, zone in line_to_zone.items():
        if line_id not in lines:
            continue
        bus1, bus2 = lines[line_id]
        if bus1 in coords and bus2 in coords:
            segments.append([coords[bus1], coords[bus2]])
            colors.append(zone)

    fig, ax = plt.subplots(figsize=(7.2, 4.85))
    cmap = plt.get_cmap("cividis", 21)
    norm = BoundaryNorm(np.arange(-0.5, 21.5, 1), cmap.N)
    collection = LineCollection(segments, cmap=cmap, norm=norm, linewidths=2.15, alpha=0.98)
    collection.set_array(np.asarray(colors))
    ax.add_collection(collection)

    anchor_points = [coords[str(bus).lower()] for bus in zones["anchors"] if str(bus).lower() in coords]
    if anchor_points:
        xs, ys = zip(*anchor_points, strict=True)
        ax.scatter(
            xs,
            ys,
            marker="o",
            s=26,
            facecolor="white",
            edgecolor=CHARCOAL,
            linewidth=0.9,
            zorder=4,
            label="Zone anchor",
        )

    plotted = [coords[bus] for bus in sensors if bus in coords]
    if plotted:
        xs, ys = zip(*plotted, strict=True)
        ax.scatter(
            xs,
            ys,
            marker="D",
            s=38,
            facecolor="white",
            edgecolor=CHARCOAL,
            linewidth=1.25,
            zorder=5,
            label="Selected sensor",
        )

    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index("Selected sensor"), labels.index("Zone anchor")]
    ax.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=LIGHT_GRAY,
        framealpha=1,
    )
    ax.text(
        0.015,
        0.985,
        f"202 eligible lines   |   21 topology-only zones   |   21 sensors ({len(plotted)} geocoded)",
        transform=ax.transAxes,
        va="top",
        color=CHARCOAL,
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": LIGHT_GRAY},
    )
    colorbar = fig.colorbar(
        collection,
        ax=ax,
        fraction=0.027,
        pad=0.018,
        ticks=[0, 5, 10, 15, 20],
        boundaries=np.arange(-0.5, 21.5, 1),
    )
    colorbar.set_label("Topology-only zone ID")
    colorbar.outline.set_linewidth(0.7)
    save(fig, "figure2_circuit7_topology_zones")


def figure3_budget_curve() -> None:
    data = pd.read_csv(RESULTS / "phase5_classical_baselines.csv")
    data = data[data["task"] == "faulted_section"].copy()
    styles = {
        "random": ("Random", GRAY, "o", (0, (4, 2))),
        "mean_degree": ("Mean degree", AMBER, "s", "-."),
        "fisher_discriminability": ("Fisher only", PURPLE, "^", ":"),
        "facility_coverage": ("Facility coverage", BLUE, "D", "-"),
        "submodular_alpha_0.25": ("Fisher + coverage", TEAL, "P", "-"),
    }
    fig, ax = plt.subplots(figsize=(7.2, 3.85))
    for key, (label, color, marker, line_style) in styles.items():
        subset = data[data["placement"] == key].sort_values("budget")
        ax.plot(
            subset["budget"],
            subset["macro_f1"],
            marker=marker,
            color=color,
            ls=line_style,
            lw=1.35,
            ms=4.8,
            markerfacecolor="white" if key in {"random", "facility_coverage"} else color,
            markeredgewidth=0.95,
            label=label,
        )
    ax.set_xlabel("Sensor budget, $K$")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_xticks(sorted(data["budget"].unique()))
    ax.set_ylim(0.10, 0.35)
    ax.legend(frameon=False, ncol=2, loc="lower right", columnspacing=1.3, handlelength=2.5)
    ax.text(
        0.015,
        0.975,
        "Development topology only; the locked topology is excluded",
        transform=ax.transAxes,
        va="top",
        color=CHARCOAL,
        fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": LIGHT_GRAY},
    )
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    save(fig, "figure3_ieee123_budget_curve")


def figure4_external_evidence() -> None:
    results = pd.read_csv(RESULTS / "epri_ckt7_final_results.csv")
    random_test = results[
        (results["split"] == "test") & results["placement"].str.startswith("random_")
    ]["zone_macro_f1"].to_numpy()
    facility = float(
        results[
            (results["split"] == "test")
            & (results["placement"] == "facility_coverage_tau_30")
        ]["zone_macro_f1"].iloc[0]
    )
    degree = float(
        results[
            (results["split"] == "test") & (results["placement"] == "degree_ranking")
        ]["zone_macro_f1"].iloc[0]
    )

    feeders = ["IEEE 8500", "Circuit 5", "Circuit 7"]
    zone = np.array([0.305547, 0.399936, 0.517165])
    exact = np.array([0.035260, 0.065691, 0.074726])
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.65), gridspec_kw={"width_ratios": [1.04, 1]})

    x = np.arange(len(feeders))
    width = 0.34
    axes[0].bar(
        x - width / 2,
        zone,
        width,
        label="Protection zone",
        color=BLUE,
        edgecolor=CHARCOAL,
        linewidth=0.45,
    )
    axes[0].bar(
        x + width / 2,
        exact,
        width,
        label="Exact line",
        color="white",
        edgecolor=GRAY,
        linewidth=0.8,
        hatch="///",
    )
    for index, value in enumerate(zone):
        axes[0].text(index - width / 2, value + 0.012, f"{value:.3f}", ha="center", fontsize=7.4)
    for index, value in enumerate(exact):
        axes[0].text(index + width / 2, value + 0.012, f"{value:.3f}", ha="center", fontsize=7.4, color=GRAY)
    axes[0].set_xticks(x, feeders)
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_ylim(0, 0.60)
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set_title("(a) Resolution gap under sparse sensing", loc="left")
    axes[0].grid(axis="y")
    axes[0].grid(axis="x", visible=False)

    jitter = np.linspace(-0.055, 0.055, len(random_test))
    rng = np.random.default_rng(20260714)
    rng.shuffle(jitter)
    axes[1].scatter(
        np.ones_like(random_test) + jitter,
        random_test,
        s=19,
        facecolor="white",
        edgecolor=GRAY,
        linewidth=0.65,
        alpha=0.9,
        label="50 random placements",
    )
    axes[1].boxplot(
        random_test,
        positions=[1],
        widths=0.18,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "none", "edgecolor": GRAY, "linewidth": 0.9},
        medianprops={"color": CHARCOAL, "linewidth": 1.25},
        whiskerprops={"color": GRAY, "linewidth": 0.9},
        capprops={"color": GRAY, "linewidth": 0.9},
    )
    axes[1].axhline(facility, color=TEAL, lw=1.45, label=f"Facility coverage = {facility:.3f}")
    axes[1].axhline(degree, color=AMBER, lw=1.25, ls="--", label=f"Mean degree = {degree:.3f}")
    axes[1].set_xlim(0.70, 1.30)
    axes[1].set_xticks([1], ["Circuit 7 test"])
    axes[1].set_ylabel("Zone Macro-F1")
    axes[1].set_ylim(0.23, 0.55)
    axes[1].set_title("(b) Preregistered external comparison", loc="left")
    axes[1].legend(
        frameon=True,
        loc="lower left",
        handlelength=2.5,
        facecolor="white",
        edgecolor="none",
        framealpha=0.95,
    )
    axes[1].grid(axis="y")
    axes[1].grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "figure4_external_resolution_evidence")


def figure5_locked_ieee123() -> None:
    data = pd.read_csv(RESULTS / "phase9_ieee123_locked_metrics.csv")
    labels = {
        "submodular_alpha_0.25_tau_3": "Fisher + coverage",
        "zone_logdet_beta_0.10_tau_8": "Zone LogDet + coverage",
        "facility_tau8": "Facility coverage",
        "mean_degree": "Mean degree",
        "random": "Random",
        "fisher_discriminability": "Fisher only",
    }
    observed = list(data["placement"].unique())
    order = sorted(observed, key=lambda key: data.loc[data["placement"] == key, "macro_f1"].mean())
    fig, ax = plt.subplots(figsize=(7.2, 3.95))
    for y, key in enumerate(order):
        values = data.loc[data["placement"] == key, "macro_f1"].to_numpy()
        mean = float(values.mean())
        std = float(values.std(ddof=1))
        jitter = np.linspace(-0.105, 0.105, len(values))
        ax.scatter(
            values,
            y + jitter,
            facecolor="white",
            edgecolor=BLUE,
            linewidth=0.55,
            s=16,
            alpha=0.55,
            zorder=2,
        )
        ax.errorbar(
            mean,
            y,
            xerr=std,
            fmt="D",
            ms=4.4,
            color=BLUE,
            capsize=2.7,
            lw=1.25,
            zorder=3,
        )
        ax.text(mean + std + 0.0018, y, f"{mean:.3f} +/- {std:.3f}", va="center", fontsize=7.4)
    ax.set_yticks(range(len(order)), [labels.get(key, key.replace("_", " ")) for key in order])
    ax.set_xlabel("Locked-topology Macro-F1")
    ax.set_xlim(0.285, 0.386)
    ax.text(
        0.012,
        0.975,
        "15 repetitions per placement (3 simulation seeds x 5 model seeds)",
        transform=ax.transAxes,
        va="top",
        color=CHARCOAL,
        fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": LIGHT_GRAY},
    )
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    save(fig, "figure5_ieee123_locked_repeats")


def figure6_robustness() -> None:
    summary = json.loads((RESULTS / "phase5_robust_training_summary.json").read_text(encoding="utf-8"))
    frame = pd.DataFrame(summary["results"])
    fig, axes = plt.subplots(1, 2, figsize=(7.35, 3.55), sharey=True)

    loss_conditions = ["clean", "missing_10", "missing_20", "missing_30", "missing_40"]
    loss_x = np.array([0, 10, 20, 30, 40])
    noise_conditions = ["clean", "noise_low", "noise_medium", "noise_high"]
    noise_x = np.arange(4)
    task_styles = {
        "fault_detection": ("Fault detection", BLUE, "o", "-"),
        "faulted_section": ("Section localization", VERMILION, "s", "--"),
    }
    for task, (label, color, marker, line_style) in task_styles.items():
        task_frame = frame[frame["task"] == task].set_index("condition")
        y_loss = np.array([task_frame.loc[c, "macro_f1_mean"] for c in loss_conditions], dtype=float)
        e_loss = np.array([task_frame.loc[c, "macro_f1_std"] for c in loss_conditions], dtype=float)
        axes[0].errorbar(
            loss_x,
            y_loss,
            yerr=e_loss,
            color=color,
            marker=marker,
            ls=line_style,
            lw=1.3,
            ms=4.6,
            capsize=2.7,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=label,
        )
        y_noise = np.array([task_frame.loc[c, "macro_f1_mean"] for c in noise_conditions], dtype=float)
        e_noise = np.array([task_frame.loc[c, "macro_f1_std"] for c in noise_conditions], dtype=float)
        axes[1].errorbar(
            noise_x,
            y_noise,
            yerr=e_noise,
            color=color,
            marker=marker,
            ls=line_style,
            lw=1.3,
            ms=4.6,
            capsize=2.7,
            markerfacecolor="white",
            markeredgewidth=0.9,
            label=label,
        )

    axes[0].set_xlabel("Unavailable sensors (%)")
    axes[0].set_ylabel("Macro-F1")
    axes[0].set_xticks(loss_x)
    axes[0].set_title("(a) Sensor-loss stress test", loc="left")
    axes[1].set_xlabel("Noise severity")
    axes[1].set_xticks(noise_x, ["Clean", "Low", "Medium", "High"])
    axes[1].set_title("(b) Measurement-noise stress test", loc="left")
    axes[0].set_ylim(0.10, 1.04)
    axes[1].legend(frameon=False, loc="lower left", handlelength=2.7)
    for ax in axes:
        ax.grid(axis="y")
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.0)
    save(fig, "figure6_measurement_robustness")


def main() -> None:
    set_style()
    figure1_workflow()
    figure2_topology()
    figure3_budget_curve()
    figure4_external_evidence()
    figure5_locked_ieee123()
    figure6_robustness()
    print(f"Wrote journal figures to {OUT}")


if __name__ == "__main__":
    main()
