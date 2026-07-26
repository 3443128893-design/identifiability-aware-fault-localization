"""Develop a coarse-to-fine prototype classifier on development feeders."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from develop_ieee8500_scale_invariant import normalize_rows


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "hierarchical_classifier_development.csv"
SUMMARY = ROOT / "results" / "hierarchical_classifier_development_summary.json"
GAMMAS = (0.0, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0)


def top_k(
    truth: np.ndarray, classes: np.ndarray, order: np.ndarray, k: int
) -> float:
    width = min(k, len(classes))
    return float(
        np.mean(np.any(classes[order[:, :width]] == truth[:, None], axis=1))
    )


def evaluate_feeder(
    feeder: str,
    feature_path: Path,
    metadata_path: Path,
    bus_path: Path,
    zone_path: Path,
    sensors: list[str],
) -> list[dict[str, object]]:
    buses = json.loads(bus_path.read_text(encoding="utf-8"))
    positions = [{bus: i for i, bus in enumerate(buses)}[bus] for bus in sensors]
    metadata = pd.read_csv(metadata_path)
    zone_report = json.loads(zone_path.read_text(encoding="utf-8"))
    line_to_zone = {str(key): str(value) for key, value in zone_report["line_to_zone"].items()}
    fault = metadata["is_fault"] == 1
    metadata.loc[fault, "zone_label"] = metadata.loc[
        fault, "faulted_element"
    ].astype(str).map(line_to_zone)
    if metadata.loc[fault, "zone_label"].isna().any():
        raise RuntimeError(f"{feeder}: faulted line lacks a topology zone")
    features = np.load(feature_path, mmap_mode="r")
    response = np.abs(features[..., 2]).sum(axis=2) / np.maximum(
        features[..., 5].sum(axis=2), 1
    )
    response = normalize_rows(np.asarray(response[:, positions], dtype=np.float64))
    train = metadata.loc[(metadata["split"] == "train") & fault]
    train_x = response[train["scenario_id"].to_numpy(dtype=int)]
    line_labels = train["faulted_element"].astype(str).to_numpy()
    zone_labels = train["zone_label"].astype(str).to_numpy()
    line_classes = np.array(sorted(np.unique(line_labels)))
    zone_classes = np.array(sorted(np.unique(zone_labels)))
    line_centroids = normalize_rows(
        np.stack([train_x[line_labels == label].mean(axis=0) for label in line_classes])
    )
    zone_centroids = normalize_rows(
        np.stack([train_x[zone_labels == label].mean(axis=0) for label in zone_classes])
    )
    zone_index = {label: index for index, label in enumerate(zone_classes)}
    line_zone_indices = np.array(
        [zone_index[line_to_zone[str(label)]] for label in line_classes], dtype=int
    )

    rows: list[dict[str, object]] = []
    for split in ("validation", "test"):
        evaluation = metadata.loc[(metadata["split"] == split) & fault]
        evaluation_x = response[evaluation["scenario_id"].to_numpy(dtype=int)]
        truth_line = evaluation["faulted_element"].astype(str).to_numpy()
        truth_zone = evaluation["zone_label"].astype(str).to_numpy()
        line_scores = evaluation_x @ line_centroids.T
        zone_scores = evaluation_x @ zone_centroids.T
        zone_order = np.argsort(-zone_scores, axis=1)
        zone_prediction = zone_classes[zone_order[:, 0]]
        for gamma in GAMMAS:
            scores = line_scores + gamma * zone_scores[:, line_zone_indices]
            order = np.argsort(-scores, axis=1)
            prediction = line_classes[order[:, 0]]
            rows.append(
                {
                    "feeder": feeder,
                    "split": split,
                    "gamma": gamma,
                    "sensor_budget": len(sensors),
                    "zone_accuracy": accuracy_score(truth_zone, zone_prediction),
                    "zone_macro_f1": f1_score(
                        truth_zone,
                        zone_prediction,
                        labels=zone_classes,
                        average="macro",
                        zero_division=0,
                    ),
                    "exact_line_accuracy": accuracy_score(truth_line, prediction),
                    "exact_line_macro_f1": f1_score(
                        truth_line,
                        prediction,
                        labels=line_classes,
                        average="macro",
                        zero_division=0,
                    ),
                    "exact_line_top3_accuracy": top_k(
                        truth_line, line_classes, order, 3
                    ),
                    "exact_line_top10_accuracy": top_k(
                        truth_line, line_classes, order, 10
                    ),
                }
            )
    return rows


def main() -> None:
    ieee_placements = json.loads(
        (ROOT / "results" / "ieee8500_hierarchical_placements.json").read_text(
            encoding="utf-8"
        )
    )
    ckt5_placements = json.loads(
        (ROOT / "results" / "epri_ckt5_external_placements.json").read_text(
            encoding="utf-8"
        )
    )
    rows = evaluate_feeder(
        "IEEE8500",
        ROOT / "data" / "processed" / "ieee8500_external_features.npy",
        ROOT / "data" / "processed" / "ieee8500_external_metadata.csv",
        ROOT / "data" / "processed" / "ieee8500_external_buses.json",
        ROOT / "results" / "ieee8500_topology_zones.json",
        ieee_placements["placements"]["zone_logdet_beta_0.00_tau_30"]["60"][
            "sensors"
        ],
    )
    rows.extend(
        evaluate_feeder(
            "EPRI_Ckt5",
            ROOT / "data" / "processed" / "epri_ckt5_external_features.npy",
            ROOT / "data" / "processed" / "epri_ckt5_external_metadata.csv",
            ROOT / "data" / "processed" / "epri_ckt5_external_buses.json",
            ROOT / "results" / "epri_ckt5_topology_zones.json",
            ckt5_placements["placements"]["facility_coverage_tau_30"]["21"][
                "sensors"
            ],
        )
    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    validation = frame.loc[frame["split"] == "validation"]
    aggregate = validation.groupby("gamma")[[
        "exact_line_accuracy",
        "exact_line_macro_f1",
        "exact_line_top3_accuracy",
        "exact_line_top10_accuracy",
    ]].mean()
    selected_gamma = float(aggregate["exact_line_macro_f1"].idxmax())
    report = {
        "status": "development on IEEE 8500 and Circuit 5 after their confirmatory roles ended",
        "classifier": "line cosine score + gamma * topology-zone cosine score",
        "selection_metric": "mean validation exact-line Macro-F1 across two development feeders",
        "selected_gamma": selected_gamma,
        "validation_by_gamma": aggregate.reset_index().to_dict(orient="records"),
        "selected_development_test": frame.loc[
            (frame["split"] == "test") & (frame["gamma"] == selected_gamma)
        ].to_dict(orient="records"),
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(aggregate.to_string())
    print(json.dumps(report["selected_development_test"], indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
