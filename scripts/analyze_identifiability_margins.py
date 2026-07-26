"""Quantify training-signature separability for Circuit 7 lines and zones."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "epri_ckt7_final_external_features.npy"
METADATA = ROOT / "data" / "processed" / "epri_ckt7_final_external_metadata.csv"
BUSES = ROOT / "data" / "processed" / "epri_ckt7_final_external_buses.json"
PLACEMENTS = ROOT / "results" / "epri_ckt7_final_placements.json"
ZONES = ROOT / "results" / "epri_ckt7_topology_zones.json"
OUTPUT = ROOT / "results" / "phase10_identifiability_margins.json"
PAIRWISE = ROOT / "results" / "phase10_identifiability_pairwise.csv"


def normalized_signatures(tensor: np.ndarray, positions: list[int]) -> np.ndarray:
    # Voltage change and angle-change phasor components; no test rows are used.
    values = tensor[:, positions, :, 2:5].reshape(len(tensor), -1).astype(np.float64)
    scale = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(scale, 1e-12)


def summarize(frame: pd.DataFrame, classes: int, training_events: int) -> dict[str, object]:
    return {
        "classes": int(classes),
        "training_events": int(training_events),
        "pair_count": int(len(frame)),
        "delta_min": float(frame["mahalanobis_delta"].min()),
        "delta_p05": float(frame["mahalanobis_delta"].quantile(0.05)),
        "delta_median": float(frame["mahalanobis_delta"].median()),
        "pairwise_accuracy_p05": float(
            frame["equal_covariance_pairwise_accuracy"].quantile(0.05)
        ),
        "pairs_below_delta_2": int((frame["mahalanobis_delta"] < 2.0).sum()),
        "fraction_below_delta_2": float((frame["mahalanobis_delta"] < 2.0).mean()),
    }


def analyze(
    x: np.ndarray, labels: np.ndarray, line_to_zone: dict[str, int]
) -> tuple[dict[str, object], pd.DataFrame]:
    classes, inverse = np.unique(labels.astype(str), return_inverse=True)
    centroids = np.vstack([x[inverse == index].mean(axis=0) for index in range(len(classes))])
    residual = np.vstack([x[inverse == index] - centroids[index] for index in range(len(classes))])
    variance = residual.var(axis=0, ddof=1)
    positive = variance[variance > 1e-12]
    floor = float(np.quantile(positive, 0.10)) if len(positive) else 1e-8
    whitened = centroids / np.sqrt(np.maximum(variance, floor))
    distances = pdist(whitened, metric="euclidean")
    rows = []
    cursor = 0
    for left in range(len(classes) - 1):
        for right in range(left + 1, len(classes)):
            delta = float(distances[cursor])
            rows.append(
                {
                    "class_a": classes[left],
                    "class_b": classes[right],
                    "zone_a": int(line_to_zone[classes[left]]),
                    "zone_b": int(line_to_zone[classes[right]]),
                    "mahalanobis_delta": delta,
                    "equal_covariance_pairwise_accuracy": float(ndtr(delta / 2.0)),
                }
            )
            cursor += 1
    frame = pd.DataFrame(rows)
    frame["same_zone"] = frame["zone_a"] == frame["zone_b"]
    summary = {
        "all_exact_line_pairs": summarize(frame, len(classes), len(x)),
        "cross_zone_line_pairs": summarize(
            frame.loc[~frame["same_zone"]], len(set(line_to_zone.values())), len(x)
        ),
        "within_zone_line_pairs": summarize(
            frame.loc[frame["same_zone"]], len(set(line_to_zone.values())), len(x)
        ),
    }
    return summary, frame


def main() -> None:
    tensor = np.load(FEATURES, mmap_mode="r")
    metadata = pd.read_csv(METADATA)
    training = metadata.loc[(metadata["split"] == "train") & (metadata["is_fault"] == 1)].copy()
    if (metadata.loc[training.index, "split"] == "test").any():
        raise RuntimeError("Test rows entered identifiability analysis")
    buses = json.loads(BUSES.read_text(encoding="utf-8"))
    bus_index = {str(bus): index for index, bus in enumerate(buses)}
    placement = json.loads(PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    sensors = placement["facility_coverage_tau_30"]["21"]["sensors"]
    positions = [bus_index[str(sensor)] for sensor in sensors]
    x = normalized_signatures(tensor[training.index.to_numpy(dtype=int)], positions)
    line_to_zone = json.loads(ZONES.read_text(encoding="utf-8"))["line_to_zone"]
    line_labels = training["faulted_element"].astype(str).to_numpy()
    summary, pairwise = analyze(x, line_labels, line_to_zone)
    pairwise.to_csv(PAIRWISE, index=False)
    report = {
        "analysis_role": "training-only descriptive identifiability diagnostic",
        "test_rows_used": False,
        "feeder": "EPRI Circuit 7",
        "placement": "facility_coverage_tau_30",
        "sensor_budget": len(sensors),
        "features": "event-L2-normalized voltage-change and angle-change components",
        "distance": "diagonal pooled-within-class Mahalanobis distance between class centroids",
        "interpretation": (
            "Under equal Gaussian covariance and equal class priors, pairwise Bayes correct "
            "probability is Phi(delta/2); this is a diagnostic model, not a guarantee for Extra Trees."
        ),
        "pairwise_summary": summary,
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {PAIRWISE}")


if __name__ == "__main__":
    main()
