from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from har.features import build_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained HAR model.")
    parser.add_argument("--data", type=Path, default=Path("data/sample_sensor_readings.csv"))
    parser.add_argument("--model", type=Path, default=Path("models/activity_model.joblib"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.data)
    model = joblib.load(args.model)

    x = build_features(data)
    y = data["activity"]
    predictions = model.predict(x)

    print(f"Loaded model: {args.model}")
    print(f"Accuracy: {accuracy_score(y, predictions):.2f}")
    print()
    print("Classification report:")
    print(classification_report(y, predictions))


if __name__ == "__main__":
    main()

