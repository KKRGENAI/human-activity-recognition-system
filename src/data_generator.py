from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ACTIVITY_PROFILES = {
    "sitting": {"acc": (0.0, 0.1, 9.8), "gyro": (0.01, 0.01, 0.01), "noise": 0.05},
    "standing": {"acc": (0.1, 0.1, 9.7), "gyro": (0.02, 0.02, 0.01), "noise": 0.06},
    "walking": {"acc": (1.2, 0.8, 9.9), "gyro": (0.08, 0.05, 0.03), "noise": 0.35},
    "running": {"acc": (3.0, 2.5, 10.8), "gyro": (0.30, 0.25, 0.18), "noise": 0.65},
    "upstairs": {"acc": (1.8, 1.1, 10.2), "gyro": (0.14, 0.10, 0.08), "noise": 0.42},
    "downstairs": {"acc": (1.6, 1.4, 9.4), "gyro": (0.16, 0.12, 0.10), "noise": 0.45},
}


def generate_activity_rows(activity: str, rows: int, rng: np.random.Generator) -> list[dict[str, float | str]]:
    profile = ACTIVITY_PROFILES[activity]
    acc_center = np.array(profile["acc"])
    gyro_center = np.array(profile["gyro"])
    noise = float(profile["noise"])

    records = []
    for _ in range(rows):
        acc = rng.normal(acc_center, noise)
        gyro = rng.normal(gyro_center, noise / 10)
        records.append(
            {
                "acc_x": round(float(acc[0]), 4),
                "acc_y": round(float(acc[1]), 4),
                "acc_z": round(float(acc[2]), 4),
                "gyro_x": round(float(gyro[0]), 4),
                "gyro_y": round(float(gyro[1]), 4),
                "gyro_z": round(float(gyro[2]), 4),
                "activity": activity,
            }
        )
    return records


def generate_dataset(rows_per_activity: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for activity in ACTIVITY_PROFILES:
        records.extend(generate_activity_rows(activity, rows_per_activity, rng))
    data = pd.DataFrame(records)
    return data.sample(frac=1, random_state=seed).reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate sample sensor data for HAR learning.")
    parser.add_argument("--rows-per-activity", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/sample_sensor_readings.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = generate_dataset(args.rows_per_activity, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)

    activities = ", ".join(sorted(data["activity"].unique()))
    print(f"Generated {len(data)} rows at {args.output}")
    print(f"Activities: {activities}")


if __name__ == "__main__":
    main()

