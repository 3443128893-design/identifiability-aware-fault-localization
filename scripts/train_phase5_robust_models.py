"""Test corruption-aware training on the selected placement using validation only."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from evaluate_phase5_robustness import (
    CONDITIONS,
    FEATURES,
    METADATA,
    PLACEMENTS,
    SEEDS,
    SELECTED_BUDGET,
    SELECTED_PLACEMENT,
    SPLITS,
    corrupt,
    flatten,
    sensor_tensor,
    top3,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "phase5_robust_training.csv"
SUMMARY = ROOT / "results" / "phase5_robust_training_summary.json"


def model(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )


def random_augmentation(clean: np.ndarray, seed: int) -> np.ndarray:
    """Apply independent bounded noise and random sensor dropout per scenario."""
    rng = np.random.default_rng(seed)
    damaged = clean.copy()
    voltage_sigma = rng.uniform(0.0, 0.02, (len(clean), 1, 1))
    angle_sigma = rng.uniform(0.0, 0.5, (len(clean), 1, 1))
    available = damaged[..., 5] > 0
    pre_noise = rng.normal(size=damaged[..., 0].shape) * voltage_sigma
    post_noise = rng.normal(size=damaged[..., 1].shape) * voltage_sigma
    damaged[..., 0] += pre_noise * damaged[..., 0] * available
    damaged[..., 1] += post_noise * damaged[..., 1] * available
    damaged[..., 2] = (damaged[..., 1] - damaged[..., 0]) * available
    angle = np.arctan2(damaged[..., 3], damaged[..., 4])
    angle += np.deg2rad(rng.normal(size=angle.shape) * angle_sigma)
    damaged[..., 3] = np.sin(angle) * available
    damaged[..., 4] = np.cos(angle) * available

    dropout_probability = rng.uniform(0.0, 0.4, (len(clean), 1))
    missing = rng.random((len(clean), clean.shape[1])) < dropout_probability
    damaged[missing] = 0.0
    return damaged


def augmented(clean: np.ndarray, seed: int) -> np.ndarray:
    return np.concatenate(
        [
            clean,
            random_augmentation(clean, seed + 10_000),
            random_augmentation(clean, seed + 20_000),
        ]
    )


def choose_threshold(truth: np.ndarray, probability: np.ndarray) -> float:
    candidates = np.linspace(0.02, 0.98, 193)
    scores = [
        f1_score(truth, probability >= threshold, average="macro")
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def main() -> None:
    archive = np.load(FEATURES)
    tensor, buses = archive["x"], archive["buses"]
    row_lookup = {
        int(scenario): row for row, scenario in enumerate(archive["scenario_ids"])
    }
    metadata = pd.read_csv(METADATA).merge(
        pd.read_csv(SPLITS),
        on=["scenario_id", "topology_id", "is_fault", "faulted_element"],
        validate="one_to_one",
    )
    metadata["tensor_row"] = metadata["scenario_id"].map(row_lookup)
    development = metadata.loc[
        metadata["split"].isin(["train", "validation"])
        & (metadata["operational_prefault"] == 1)
    ]
    if (development["split"] == "test").any():
        raise RuntimeError("Locked test rows entered robust training")
    train = development.loc[development["split"] == "train"]
    validation = development.loc[development["split"] == "validation"]
    train_fault = train.loc[train["is_fault"] == 1]
    validation_fault = validation.loc[validation["is_fault"] == 1]
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))["placements"]
    sensors = placements[SELECTED_PLACEMENT][SELECTED_BUDGET]["sensors"]
    train_clean = sensor_tensor(
        tensor, buses, sensors, train["tensor_row"].to_numpy(dtype=int)
    )
    validation_clean = sensor_tensor(
        tensor, buses, sensors, validation["tensor_row"].to_numpy(dtype=int)
    )
    train_fault_clean = sensor_tensor(
        tensor, buses, sensors, train_fault["tensor_row"].to_numpy(dtype=int)
    )
    validation_fault_clean = sensor_tensor(
        tensor,
        buses,
        sensors,
        validation_fault["tensor_row"].to_numpy(dtype=int),
    )
    y_train = train["is_fault"].to_numpy()
    y_validation = validation["is_fault"].to_numpy()
    y_train_fault = train_fault["faulted_element"].to_numpy()
    y_validation_fault = validation_fault["faulted_element"].to_numpy()

    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for seed_index, seed in enumerate(SEEDS):
        localizer = model(seed)
        localizer.fit(
            flatten(augmented(train_fault_clean, seed)),
            np.tile(y_train_fault, 3),
        )

        fit_indices, calibration_indices = train_test_split(
            np.arange(len(train_clean)),
            test_size=0.2,
            random_state=seed,
            stratify=y_train,
        )
        calibration_model = model(seed)
        calibration_fit = augmented(train_clean[fit_indices], seed)
        calibration_model.fit(
            flatten(calibration_fit), np.tile(y_train[fit_indices], 3)
        )
        calibration_clean = train_clean[calibration_indices]
        calibration_x = np.concatenate(
            [
                calibration_clean,
                random_augmentation(calibration_clean, seed + 30_000),
            ]
        )
        calibration_y = np.tile(y_train[calibration_indices], 2)
        threshold = choose_threshold(
            calibration_y,
            calibration_model.predict_proba(flatten(calibration_x))[:, 1],
        )
        detector = model(seed)
        detector.fit(
            flatten(augmented(train_clean, seed)),
            np.tile(y_train, 3),
        )

        for condition_index, (
            condition,
            voltage_sigma,
            angle_sigma,
            missing_fraction,
        ) in enumerate(CONDITIONS):
            corruption_seed = seed + 1000 * condition_index
            fault_x = flatten(
                corrupt(
                    validation_fault_clean,
                    voltage_sigma,
                    angle_sigma,
                    missing_fraction,
                    corruption_seed,
                )
            )
            fault_prediction = localizer.predict(fault_x)
            fault_probability = localizer.predict_proba(fault_x)
            rows.append(
                {
                    "task": "faulted_section",
                    "seed": seed,
                    "condition": condition,
                    "threshold": np.nan,
                    "accuracy": accuracy_score(y_validation_fault, fault_prediction),
                    "balanced_accuracy": balanced_accuracy_score(
                        y_validation_fault, fault_prediction
                    ),
                    "macro_f1": f1_score(
                        y_validation_fault,
                        fault_prediction,
                        average="macro",
                        zero_division=0,
                    ),
                    "top3_accuracy": top3(
                        y_validation_fault, fault_probability, localizer.classes_
                    ),
                    "roc_auc": np.nan,
                }
            )

            detection_x = flatten(
                corrupt(
                    validation_clean,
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
                    "accuracy": accuracy_score(y_validation, detection_prediction),
                    "balanced_accuracy": balanced_accuracy_score(
                        y_validation, detection_prediction
                    ),
                    "macro_f1": f1_score(
                        y_validation,
                        detection_prediction,
                        average="macro",
                        zero_division=0,
                    ),
                    "top3_accuracy": np.nan,
                    "roc_auc": roc_auc_score(y_validation, detection_probability),
                }
            )
        print(f"completed robust seed {seed_index + 1}/{len(SEEDS)}", flush=True)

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
        "training": "clean plus two bounded random corruptions",
        "threshold_selection": "training-only 80/20 stratified calibration",
        "test_split_evaluated": False,
        "elapsed_seconds": time.perf_counter() - started,
        "results": records.reset_index().to_dict(orient="records"),
    }
    SUMMARY.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(aggregate.to_string())
    print(f"Wrote {OUTPUT}")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
