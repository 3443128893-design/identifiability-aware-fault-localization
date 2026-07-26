"""Repeat placement comparisons and test validation-time measurement corruption."""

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


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "phase5_dense_features.npz"
METADATA = ROOT / "data" / "interim" / "ieee123_phase5_metadata.csv"
SPLITS = ROOT / "data" / "processed" / "phase5_split_manifest.csv"
PLACEMENTS = ROOT / "results" / "phase5_sensor_placements.json"
REPEATS_OUTPUT = ROOT / "results" / "phase5_budget30_repeats.csv"
ROBUSTNESS_OUTPUT = ROOT / "results" / "phase5_validation_robustness.csv"
SUMMARY_OUTPUT = ROOT / "results" / "phase5_robustness_summary.json"
SEEDS = (20260713, 20260714, 20260715, 20260716, 20260717)
SELECTED_PLACEMENT = "submodular_alpha_0.25"
SELECTED_BUDGET = "30"
NOISE_LEVELS = (
    ("clean", 0.0, 0.0, 0.0),
    ("noise_low", 0.005, 0.1, 0.0),
    ("noise_medium", 0.01, 0.2, 0.0),
    ("noise_high", 0.02, 0.5, 0.0),
)
MISSING_LEVELS = tuple(
    (f"missing_{int(fraction * 100):02d}", 0.0, 0.0, fraction)
    for fraction in (0.1, 0.2, 0.3, 0.4)
)
CONDITIONS = NOISE_LEVELS + MISSING_LEVELS


def model(seed: int) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )


def sensor_tensor(
    tensor: np.ndarray, buses: np.ndarray, sensors: list[str], rows: np.ndarray
) -> np.ndarray:
    index = {str(bus): position for position, bus in enumerate(buses)}
    positions = [index[bus] for bus in sensors]
    return tensor[rows][:, positions, :, :]


def flatten(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1)


def top3(
    truth: np.ndarray, probabilities: np.ndarray, classes: np.ndarray
) -> float:
    indices = np.argpartition(probabilities, -3, axis=1)[:, -3:]
    return float(np.mean(np.any(classes[indices] == truth[:, None], axis=1)))


def corrupt(
    clean: np.ndarray,
    voltage_sigma: float,
    angle_sigma_deg: float,
    missing_fraction: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    damaged = clean.copy()
    if voltage_sigma:
        pre_noise = rng.normal(0.0, voltage_sigma, damaged[..., 0].shape)
        post_noise = rng.normal(0.0, voltage_sigma, damaged[..., 1].shape)
        available = damaged[..., 5] > 0
        damaged[..., 0] += (pre_noise * damaged[..., 0]) * available
        damaged[..., 1] += (post_noise * damaged[..., 1]) * available
        damaged[..., 2] = (damaged[..., 1] - damaged[..., 0]) * available
    if angle_sigma_deg:
        angle = np.arctan2(damaged[..., 3], damaged[..., 4])
        angle += np.deg2rad(
            rng.normal(0.0, angle_sigma_deg, damaged[..., 3].shape)
        )
        available = damaged[..., 5] > 0
        damaged[..., 3] = np.sin(angle) * available
        damaged[..., 4] = np.cos(angle) * available
    if missing_fraction:
        sensor_count = damaged.shape[1]
        missing_count = max(1, round(sensor_count * missing_fraction))
        missing = rng.choice(sensor_count, size=missing_count, replace=False)
        damaged[:, missing, :, :] = 0.0
    return damaged


def localization_metrics(
    classifier: ExtraTreesClassifier, x: np.ndarray, truth: np.ndarray
) -> dict[str, float]:
    prediction = classifier.predict(x)
    probability = classifier.predict_proba(x)
    return {
        "accuracy": accuracy_score(truth, prediction),
        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, average="macro", zero_division=0),
        "top3_accuracy": top3(truth, probability, classifier.classes_),
        "roc_auc": np.nan,
    }


def detection_metrics(
    classifier: ExtraTreesClassifier, x: np.ndarray, truth: np.ndarray
) -> dict[str, float]:
    prediction = classifier.predict(x)
    probability = classifier.predict_proba(x)[:, 1]
    return {
        "accuracy": accuracy_score(truth, prediction),
        "balanced_accuracy": balanced_accuracy_score(truth, prediction),
        "macro_f1": f1_score(truth, prediction, average="macro", zero_division=0),
        "top3_accuracy": np.nan,
        "roc_auc": roc_auc_score(truth, probability),
    }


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
        raise RuntimeError("Locked test rows entered robustness evaluation")
    train = development.loc[development["split"] == "train"]
    validation = development.loc[development["split"] == "validation"]
    train_fault = train.loc[train["is_fault"] == 1]
    validation_fault = validation.loc[validation["is_fault"] == 1]
    train_rows = train["tensor_row"].to_numpy(dtype=int)
    validation_rows = validation["tensor_row"].to_numpy(dtype=int)
    train_fault_rows = train_fault["tensor_row"].to_numpy(dtype=int)
    validation_fault_rows = validation_fault["tensor_row"].to_numpy(dtype=int)
    y_train_fault = train_fault["faulted_element"].to_numpy()
    y_validation_fault = validation_fault["faulted_element"].to_numpy()
    placements = json.loads(PLACEMENTS.read_text(encoding="utf-8"))["placements"]

    repeat_rows: list[dict[str, object]] = []
    robustness_rows: list[dict[str, object]] = []
    started = time.perf_counter()
    for seed_index, seed in enumerate(SEEDS):
        for placement_name, budget_data in placements.items():
            sensors = budget_data[SELECTED_BUDGET]["sensors"]
            train_x = flatten(
                sensor_tensor(tensor, buses, sensors, train_fault_rows)
            )
            validation_clean = sensor_tensor(
                tensor, buses, sensors, validation_fault_rows
            )
            localizer = model(seed)
            localizer.fit(train_x, y_train_fault)
            metrics = localization_metrics(
                localizer, flatten(validation_clean), y_validation_fault
            )
            repeat_rows.append(
                {
                    "seed": seed,
                    "placement": placement_name,
                    "budget": int(SELECTED_BUDGET),
                    **metrics,
                }
            )

            if placement_name == SELECTED_PLACEMENT:
                for condition_index, (
                    condition,
                    voltage_sigma,
                    angle_sigma,
                    missing_fraction,
                ) in enumerate(CONDITIONS):
                    corrupted = corrupt(
                        validation_clean,
                        voltage_sigma,
                        angle_sigma,
                        missing_fraction,
                        seed + 1000 * condition_index,
                    )
                    robustness_rows.append(
                        {
                            "task": "faulted_section",
                            "seed": seed,
                            "condition": condition,
                            "voltage_noise_sigma_fraction": voltage_sigma,
                            "angle_noise_sigma_deg": angle_sigma,
                            "missing_sensor_fraction": missing_fraction,
                            **localization_metrics(
                                localizer, flatten(corrupted), y_validation_fault
                            ),
                        }
                    )

        selected_sensors = placements[SELECTED_PLACEMENT][SELECTED_BUDGET]["sensors"]
        detector_train = flatten(sensor_tensor(tensor, buses, selected_sensors, train_rows))
        detector_validation_clean = sensor_tensor(
            tensor, buses, selected_sensors, validation_rows
        )
        detector = model(seed)
        detector.fit(detector_train, train["is_fault"].to_numpy())
        for condition_index, (
            condition,
            voltage_sigma,
            angle_sigma,
            missing_fraction,
        ) in enumerate(CONDITIONS):
            corrupted = corrupt(
                detector_validation_clean,
                voltage_sigma,
                angle_sigma,
                missing_fraction,
                seed + 1000 * condition_index,
            )
            robustness_rows.append(
                {
                    "task": "fault_detection",
                    "seed": seed,
                    "condition": condition,
                    "voltage_noise_sigma_fraction": voltage_sigma,
                    "angle_noise_sigma_deg": angle_sigma,
                    "missing_sensor_fraction": missing_fraction,
                    **detection_metrics(
                        detector,
                        flatten(corrupted),
                        validation["is_fault"].to_numpy(),
                    ),
                }
            )
        print(f"completed seed {seed_index + 1}/{len(SEEDS)}", flush=True)

    repeats = pd.DataFrame(repeat_rows)
    robustness = pd.DataFrame(robustness_rows)
    repeats.to_csv(REPEATS_OUTPUT, index=False)
    robustness.to_csv(ROBUSTNESS_OUTPUT, index=False)
    repeat_summary = (
        repeats.groupby("placement")[["accuracy", "macro_f1", "top3_accuracy"]]
        .agg(["mean", "std"])
        .round(6)
    )
    robustness_summary = (
        robustness.groupby(["task", "condition"])[
            ["accuracy", "balanced_accuracy", "macro_f1", "top3_accuracy", "roc_auc"]
        ]
        .agg(["mean", "std"])
        .round(6)
    )
    repeat_records = repeat_summary.copy()
    repeat_records.columns = ["_".join(column) for column in repeat_records.columns]
    robustness_records = robustness_summary.copy()
    robustness_records.columns = [
        "_".join(column) for column in robustness_records.columns
    ]
    summary = {
        "placement": SELECTED_PLACEMENT,
        "budget": int(SELECTED_BUDGET),
        "seeds": list(SEEDS),
        "test_split_evaluated": False,
        "elapsed_seconds": time.perf_counter() - started,
        "repeat_summary": repeat_records.reset_index().to_dict(orient="records"),
        "robustness_summary": robustness_records.reset_index().to_dict(
            orient="records"
        ),
    }
    SUMMARY_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(repeat_summary.to_string())
    print(robustness_summary.to_string())
    print(f"Wrote {REPEATS_OUTPUT}")
    print(f"Wrote {ROBUSTNESS_OUTPUT}")
    print(f"Wrote {SUMMARY_OUTPUT}")


if __name__ == "__main__":
    main()
