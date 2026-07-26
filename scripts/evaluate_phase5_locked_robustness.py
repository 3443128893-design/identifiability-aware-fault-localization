"""Evaluate the frozen corruption-aware models on the locked IEEE 123 test topology."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from evaluate_phase5_robustness import CONDITIONS, SEEDS, corrupt, flatten, top3
from train_phase5_robust_models import augmented, choose_threshold, model, random_augmentation


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase5_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
PLACEMENTS = ROOT / "results" / "phase5_tau_sensor_placements.json"
FREEZE = ROOT / "results" / "method_freeze.json"
OUTPUT = ROOT / "results" / "phase5_locked_test_robustness.csv"
SUMMARY = ROOT / "results" / "phase5_locked_test_robustness_summary.json"


def main() -> None:
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    if freeze["selected_method"]["tau_hops"] != 8.0:
        raise RuntimeError("Frozen tau mismatch")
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
        (metadata["split"] == "train") & (metadata["operational_prefault"] == 1)
    ]
    test = metadata.loc[
        (metadata["split"] == "test") & (metadata["operational_prefault"] == 1)
    ]
    train_fault = train.loc[train["is_fault"] == 1]
    test_fault = test.loc[test["is_fault"] == 1]
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    sensors = placements["submodular_tau_8"]["30"]["sensors"]
    positions = [bus_index[bus] for bus in sensors]
    train_clean = tensor[train["tensor_row"].to_numpy(dtype=int)][:, positions]
    test_clean = tensor[test["tensor_row"].to_numpy(dtype=int)][:, positions]
    train_fault_clean = tensor[train_fault["tensor_row"].to_numpy(dtype=int)][
        :, positions
    ]
    test_fault_clean = tensor[test_fault["tensor_row"].to_numpy(dtype=int)][
        :, positions
    ]
    y_train = train["is_fault"].to_numpy()
    y_test = test["is_fault"].to_numpy()
    y_train_fault = train_fault["faulted_element"].to_numpy()
    y_test_fault = test_fault["faulted_element"].to_numpy()

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for seed_index, seed in enumerate(SEEDS):
        localizer = model(seed)
        localizer.fit(
            flatten(augmented(train_fault_clean, seed)), np.tile(y_train_fault, 3)
        )
        fit_indices, calibration_indices = train_test_split(
            np.arange(len(train_clean)),
            test_size=0.2,
            stratify=y_train,
            random_state=seed,
        )
        calibration_model = model(seed)
        calibration_model.fit(
            flatten(augmented(train_clean[fit_indices], seed)),
            np.tile(y_train[fit_indices], 3),
        )
        calibration_clean = train_clean[calibration_indices]
        calibration_x = np.concatenate(
            [
                calibration_clean,
                random_augmentation(calibration_clean, seed + 30_000),
            ]
        )
        threshold = choose_threshold(
            np.tile(y_train[calibration_indices], 2),
            calibration_model.predict_proba(flatten(calibration_x))[:, 1],
        )
        detector = model(seed)
        detector.fit(flatten(augmented(train_clean, seed)), np.tile(y_train, 3))

        for condition_index, (
            condition,
            voltage_sigma,
            angle_sigma,
            missing_fraction,
        ) in enumerate(CONDITIONS):
            corruption_seed = seed + 1000 * condition_index
            fault_x = flatten(
                corrupt(
                    test_fault_clean,
                    voltage_sigma,
                    angle_sigma,
                    missing_fraction,
                    corruption_seed,
                )
            )
            fault_probability = localizer.predict_proba(fault_x)
            fault_prediction = localizer.classes_[np.argmax(fault_probability, axis=1)]
            rows.append(
                {
                    "task": "faulted_section",
                    "seed": seed,
                    "condition": condition,
                    "threshold": np.nan,
                    "accuracy": accuracy_score(y_test_fault, fault_prediction),
                    "balanced_accuracy": balanced_accuracy_score(
                        y_test_fault, fault_prediction
                    ),
                    "macro_f1": f1_score(
                        y_test_fault,
                        fault_prediction,
                        average="macro",
                        zero_division=0,
                    ),
                    "top3_accuracy": top3(
                        y_test_fault, fault_probability, localizer.classes_
                    ),
                    "roc_auc": np.nan,
                }
            )
            detection_x = flatten(
                corrupt(
                    test_clean,
                    voltage_sigma,
                    angle_sigma,
                    missing_fraction,
                    corruption_seed,
                )
            )
            detection_probability = detector.predict_proba(detection_x)[:, 1]
            detection_prediction = detection_probability >= threshold
            rows.append(
                {
                    "task": "fault_detection",
                    "seed": seed,
                    "condition": condition,
                    "threshold": threshold,
                    "accuracy": accuracy_score(y_test, detection_prediction),
                    "balanced_accuracy": balanced_accuracy_score(
                        y_test, detection_prediction
                    ),
                    "macro_f1": f1_score(
                        y_test,
                        detection_prediction,
                        average="macro",
                        zero_division=0,
                    ),
                    "top3_accuracy": np.nan,
                    "roc_auc": roc_auc_score(y_test, detection_probability),
                }
            )
        print(f"completed locked robust seed {seed_index + 1}/{len(SEEDS)}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT, index=False)
    aggregate = (
        frame.groupby(["task", "condition"])[
            ["accuracy", "balanced_accuracy", "macro_f1", "top3_accuracy", "roc_auc"]
        ]
        .agg(["mean", "std"])
        .round(6)
    )
    records = aggregate.copy()
    records.columns = ["_".join(column) for column in records.columns]
    report = {
        "evaluation": "one-time locked test robustness under frozen protocol",
        "topology": "tie7_open_l105",
        "test_parameters_retuned": False,
        "elapsed_seconds": time.perf_counter() - started,
        "results": records.reset_index().to_dict(orient="records"),
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(aggregate.to_string())
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
