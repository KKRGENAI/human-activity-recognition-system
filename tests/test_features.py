import pandas as pd

from src.har.features import FEATURE_COLUMNS, build_features


def test_build_features_returns_expected_columns():
    data = pd.DataFrame(
        [
            {
                "acc_x": 1.0,
                "acc_y": 2.0,
                "acc_z": 9.8,
                "gyro_x": 0.1,
                "gyro_y": 0.2,
                "gyro_z": 0.3,
            }
        ]
    )

    features = build_features(data)

    assert list(features.columns) == FEATURE_COLUMNS
    assert len(features) == 1
    assert features["signal_magnitude_area"].iloc[0] > 0

