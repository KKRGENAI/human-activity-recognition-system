# Human Activity Recognition System

Student-friendly AI project by **KKRGENAI**

This project builds a simple smart activity recognition system like the basic idea used in watches and fitness bands. It uses simulated accelerometer and gyroscope sensor readings to classify human activities such as walking, running, sitting, standing, upstairs, and downstairs.

The project starts with a simple machine learning model and then trains a stronger model so students can compare both approaches.

## Project Goals

- Understand how wearable devices convert motion sensor data into activity labels.
- Generate easy sample sensor data for learning.
- Train a simple model: Logistic Regression.
- Train a more advanced model: Random Forest.
- Compare model performance.
- Predict activity from new sensor readings.

## How The Product Works

Smart watches and bands collect tiny motion measurements many times per second.

- Accelerometer: measures movement along x, y, and z axes.
- Gyroscope: measures rotation along x, y, and z axes.
- Feature extraction: converts raw readings into useful numbers such as mean, standard deviation, energy, and signal magnitude.
- Machine learning model: learns patterns from labeled examples.
- Prediction: classifies a new motion window as walking, running, sitting, and so on.

This project follows the same structure in a simple way:

```text
sensor readings -> feature extraction -> train model -> evaluate -> predict activity
```

## Folder Structure

```text
human-activity-recognition-system/
├── README.md
├── requirements.txt
├── data/
│   └── sample_sensor_readings.csv
├── docs/
│   └── STUDENT_GUIDE.md
├── outputs/
│   └── example_predictions.json
├── src/
│   ├── data_generator.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── train_model.py
│   └── har/
│       ├── __init__.py
│       └── features.py
└── tests/
    └── test_features.py
```

## Setup

Run these Bash commands from the project folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, use:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Step 1: Generate Training Data

```bash
python src/data_generator.py --rows-per-activity 300 --output data/sample_sensor_readings.csv
```

Expected output:

```text
Generated 1800 rows at data/sample_sensor_readings.csv
Activities: downstairs, running, sitting, standing, upstairs, walking
```

## Step 2: Train Simple And Advanced Models

```bash
python src/train_model.py --data data/sample_sensor_readings.csv --model-dir models
```

Expected output example:

```text
Training rows: 1440
Test rows: 360

Simple model: Logistic Regression
Accuracy: 0.89

Advanced model: Random Forest
Accuracy: 0.91

Best model saved to models/activity_model.joblib
Metrics saved to models/metrics.json
```

## Step 3: Evaluate The Saved Model

```bash
python src/evaluate.py --data data/sample_sensor_readings.csv --model models/activity_model.joblib
```

Expected output example:

```text
Loaded model: models/activity_model.joblib
Accuracy: 0.97

Classification report:
              precision    recall  f1-score
downstairs         0.98      0.99      0.98
running            1.00      1.00      1.00
...
```

## Step 4: Predict A New Activity

```bash
python src/predict.py --model models/activity_model.joblib --acc-x 1.2 --acc-y 0.8 --acc-z 9.9 --gyro-x 0.08 --gyro-y 0.05 --gyro-z 0.03
```

Expected output:

```json
{
  "predicted_activity": "walking",
  "confidence": 0.9954
}
```

## Run Tests

```bash
pytest
```

## Algorithms Used

### Simple Algorithm: Logistic Regression

Good first model for students. It is fast, easy to train, and gives a useful baseline.

### Advanced Algorithm: Random Forest

Better for nonlinear sensor patterns. It combines many decision trees and usually performs well on tabular sensor features.

## Student Tasks

1. Run the project exactly as shown above.
2. Change `--rows-per-activity` to `100`, `500`, and `1000`.
3. Compare accuracy values.
4. Try different prediction values in `src/predict.py`.
5. Open `src/har/features.py` and study how features are created.
6. Add a new activity such as `jumping` in `src/data_generator.py`.

## KKRGENAI Information

KKR Gen AI Solutions focuses on AI solutions, data analytics, software development, app and web development, cloud management, and AI training. KKRGenAI Innovations supports training programs, product development, and proof-of-concept initiatives for real-world AI applications.

- Website: https://kkrgenaiinnovations.com/
- Email: info@kkrgenaiinnovations.com
- WhatsApp: +1 470-861-6312
- X: https://x.com/kkr_genai_
- Facebook: https://www.facebook.com/kkrgenaiinnovations
- Instagram: https://www.instagram.com/kkrgenaiinnovations/
- LinkedIn: https://www.linkedin.com/company/kkr-genai-innovations/about/

## Git Contributor

```text
KKRGENAI <info@kkrgenaiinnovations.com>
```

## Notes For Students

This project uses generated learning data, not medical-grade wearable data. Real smart watches use larger datasets, sensor windows, calibration, signal processing, and device-specific optimization.
