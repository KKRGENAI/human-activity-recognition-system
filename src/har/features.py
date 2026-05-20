from __future__ import annotations

import numpy as np
import pandas as pd


SENSOR_COLUMNS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
FEATURE_COLUMNS = [
    "acc_mean",
    "acc_std",
    "acc_energy",
    "gyro_mean",
    "gyro_std",
    "gyro_energy",
    "signal_magnitude_area",
]


def validate_sensor_frame(data: pd.DataFrame) -> None:
    missing = [column for column in SENSOR_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing sensor columns: {', '.join(missing)}")


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Convert raw sensor rows into model-ready features."""
    validate_sensor_frame(data)

    acc_values = data[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=float)
    gyro_values = data[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(dtype=float)

    features = pd.DataFrame(
        {
            "acc_mean": acc_values.mean(axis=1),
            "acc_std": acc_values.std(axis=1),
            "acc_energy": np.square(acc_values).mean(axis=1),
            "gyro_mean": gyro_values.mean(axis=1),
            "gyro_std": gyro_values.std(axis=1),
            "gyro_energy": np.square(gyro_values).mean(axis=1),
            "signal_magnitude_area": np.abs(acc_values).sum(axis=1)
            + np.abs(gyro_values).sum(axis=1),
        }
    )
    return features[FEATURE_COLUMNS]


def build_single_prediction_frame(
    acc_x: float,
    acc_y: float,
    acc_z: float,
    gyro_x: float,
    gyro_y: float,
    gyro_z: float,
) -> pd.DataFrame:
    raw = pd.DataFrame(
        [
            {
                "acc_x": acc_x,
                "acc_y": acc_y,
                "acc_z": acc_z,
                "gyro_x": gyro_x,
                "gyro_y": gyro_y,
                "gyro_z": gyro_z,
            }
        ]
    )
    return build_features(raw)

