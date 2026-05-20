from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from har.features import build_single_prediction_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one activity from sensor values.")
    parser.add_argument("--model", type=Path, default=Path("models/activity_model.joblib"))
    parser.add_argument("--acc-x", type=float, required=True)
    parser.add_argument("--acc-y", type=float, required=True)
    parser.add_argument("--acc-z", type=float, required=True)
    parser.add_argument("--gyro-x", type=float, required=True)
    parser.add_argument("--gyro-y", type=float, required=True)
    parser.add_argument("--gyro-z", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = joblib.load(args.model)
    features = build_single_prediction_frame(
        args.acc_x,
        args.acc_y,
        args.acc_z,
        args.gyro_x,
        args.gyro_y,
        args.gyro_z,
    )
    predicted_activity = model.predict(features)[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(features).max())

    output = {"predicted_activity": predicted_activity}
    if confidence is not None:
        output["confidence"] = round(confidence, 4)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

