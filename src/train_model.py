from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from har.features import build_features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train simple and advanced HAR models.")
    parser.add_argument("--data", type=Path, default=Path("data/sample_sensor_readings.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def train_and_score(name: str, model: Pipeline | RandomForestClassifier, x_train, x_test, y_train, y_test) -> dict:
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    return {
        "name": name,
        "model": model,
        "accuracy": accuracy,
        "report": classification_report(y_test, predictions, output_dict=True),
    }


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.data)
    if "activity" not in data.columns:
        raise ValueError("Dataset must contain an activity column.")

    x = build_features(data)
    y = data["activity"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=args.seed,
        stratify=y,
    )

    simple_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    advanced_model = RandomForestClassifier(
        n_estimators=160,
        max_depth=10,
        random_state=args.seed,
        class_weight="balanced",
    )

    simple_result = train_and_score("Logistic Regression", simple_model, x_train, x_test, y_train, y_test)
    advanced_result = train_and_score("Random Forest", advanced_model, x_train, x_test, y_train, y_test)
    best_result = max([simple_result, advanced_result], key=lambda item: item["accuracy"])

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / "activity_model.joblib"
    metrics_path = args.model_dir / "metrics.json"

    joblib.dump(best_result["model"], model_path)
    metrics = {
        "training_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "simple_model": {
            "name": simple_result["name"],
            "accuracy": round(float(simple_result["accuracy"]), 4),
        },
        "advanced_model": {
            "name": advanced_result["name"],
            "accuracy": round(float(advanced_result["accuracy"]), 4),
        },
        "best_model": best_result["name"],
        "classification_report": best_result["report"],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Training rows: {len(x_train)}")
    print(f"Test rows: {len(x_test)}")
    print()
    print("Simple model: Logistic Regression")
    print(f"Accuracy: {simple_result['accuracy']:.2f}")
    print()
    print("Advanced model: Random Forest")
    print(f"Accuracy: {advanced_result['accuracy']:.2f}")
    print()
    print(f"Best model saved to {model_path}")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()

