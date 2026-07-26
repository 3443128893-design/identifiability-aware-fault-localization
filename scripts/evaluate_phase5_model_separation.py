"""Check whether placement ordering persists across downstream model families."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase5_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
BASE_PLACEMENTS = ROOT / "results" / "phase5_sensor_placements_extended.json"
TAU_PLACEMENTS = ROOT / "results" / "phase5_tau_sensor_placements.json"
OUTPUT = ROOT / "results" / "phase5_model_separation.csv"
SUMMARY = ROOT / "results" / "phase5_model_separation_summary.json"
METHODS = ("random", "facility_coverage", "d_optimal")
SELECTED = "frozen_joint_alpha_0.25_tau_8"
SEED = 20260713


def models() -> dict[str, object]:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced_subsample",
            max_features="sqrt",
            n_jobs=-1,
            random_state=SEED,
        ),
        "linear_sgd_logistic": make_pipeline(
            StandardScaler(),
            SGDClassifier(
                loss="log_loss",
                alpha=1e-4,
                class_weight="balanced",
                max_iter=300,
                tol=1e-3,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=10,
                random_state=SEED,
            ),
        ),
        "nearest_centroid": make_pipeline(StandardScaler(), NearestCentroid()),
    }


def scores(classifier: object, x: np.ndarray) -> np.ndarray | None:
    if hasattr(classifier, "predict_proba"):
        return classifier.predict_proba(x)
    if hasattr(classifier, "decision_function"):
        decision = classifier.decision_function(x)
        decision -= decision.max(axis=1, keepdims=True)
        probability = np.exp(decision)
        return probability / probability.sum(axis=1, keepdims=True)
    return None


def main() -> None:
    archive = np.load(FEATURES)
    tensor, buses = archive["x"], archive["buses"]
    row_lookup = {
        int(scenario): row for row, scenario in enumerate(archive["scenario_ids"])
    }
    bus_index = {str(bus): index for index, bus in enumerate(buses)}
    metadata = pd.read_csv(METADATA).merge(
        pd.read_csv(SPLITS),
        on=["scenario_id", "topology_id", "is_fault", "faulted_element"],
        validate="one_to_one",
    )
    metadata["tensor_row"] = metadata["scenario_id"].map(row_lookup)
    train = metadata.loc[
        (metadata["split"] == "train")
        & (metadata["operational_prefault"] == 1)
        & (metadata["is_fault"] == 1)
    ]
    validation = metadata.loc[
        (metadata["split"] == "validation")
        & (metadata["operational_prefault"] == 1)
        & (metadata["is_fault"] == 1)
    ]
    base = json.loads(BASE_PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    tau = json.loads(TAU_PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    sensors = {method: base[method]["30"]["sensors"] for method in METHODS}
    sensors[SELECTED] = tau["submodular_tau_8"]["30"]["sensors"]
    y_train = train["faulted_element"].to_numpy()
    y_validation = validation["faulted_element"].to_numpy()
    train_rows = train["tensor_row"].to_numpy(dtype=int)
    validation_rows = validation["tensor_row"].to_numpy(dtype=int)

    rows: list[dict[str, object]] = []
    for placement, selected_buses in sensors.items():
        positions = [bus_index[bus] for bus in selected_buses]
        x = tensor[:, positions].reshape(len(tensor), -1)
        for model_name, classifier in models().items():
            started = time.perf_counter()
            classifier.fit(x[train_rows], y_train)
            prediction = classifier.predict(x[validation_rows])
            probability = scores(classifier, x[validation_rows])
            top3 = np.nan
            if probability is not None:
                indices = np.argpartition(probability, -3, axis=1)[:, -3:]
                top3 = float(
                    np.mean(
                        np.any(classifier.classes_[indices] == y_validation[:, None], axis=1)
                    )
                )
            rows.append(
                {
                    "placement": placement,
                    "budget": 30,
                    "model": model_name,
                    "accuracy": accuracy_score(y_validation, prediction),
                    "balanced_accuracy": balanced_accuracy_score(
                        y_validation, prediction
                    ),
                    "macro_f1": f1_score(
                        y_validation, prediction, average="macro", zero_division=0
                    ),
                    "top3_accuracy": top3,
                    "seconds": time.perf_counter() - started,
                }
            )
            print(f"completed {placement} / {model_name}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    ranking = frame.sort_values(["model", "macro_f1"], ascending=[True, False])
    report = {
        "split": "validation only",
        "test_split_used": False,
        "results": ranking.to_dict(orient="records"),
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(ranking.to_string(index=False))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
