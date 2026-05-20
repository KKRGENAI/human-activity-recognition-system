# Student Guide: Human Activity Recognition System

## 1. What You Are Building

You are building a small AI system that reads motion sensor numbers and predicts the human activity. This is similar to the idea used in smart watches, fitness bands, and mobile health apps.

## 2. What You Will Learn

- What accelerometer and gyroscope data means.
- How AI models learn from labeled examples.
- Why we start with a simple algorithm before using a complex one.
- How to train, test, and use a saved machine learning model.

## 3. Important Columns

| Column | Meaning |
| --- | --- |
| `acc_x` | Acceleration on x axis |
| `acc_y` | Acceleration on y axis |
| `acc_z` | Acceleration on z axis |
| `gyro_x` | Rotation on x axis |
| `gyro_y` | Rotation on y axis |
| `gyro_z` | Rotation on z axis |
| `activity` | Correct activity label |

## 4. Execution Steps

### Step A: Install Requirements

```bash
pip install -r requirements.txt
```

### Step B: Create Data

```bash
python src/data_generator.py
```

### Step C: Train Models

```bash
python src/train_model.py
```

### Step D: Test The Model

```bash
python src/evaluate.py
```

### Step E: Predict New Activity

```bash
python src/predict.py --acc-x 3.1 --acc-y 2.4 --acc-z 10.7 --gyro-x 0.31 --gyro-y 0.24 --gyro-z 0.18
```

## 5. Why Two Models?

Logistic Regression is used first because it is simple and gives a baseline result.

Random Forest is used next because it can learn more complex patterns from sensor data.

## 6. Mini Experiments

Try these changes:

```bash
python src/data_generator.py --rows-per-activity 50
python src/train_model.py
```

Then try:

```bash
python src/data_generator.py --rows-per-activity 1000
python src/train_model.py
```

Question: What happens to accuracy when more data is used?

## 7. Common Errors

### Error: No module named pandas

Run:

```bash
pip install -r requirements.txt
```

### Error: Model file not found

Run training first:

```bash
python src/train_model.py
```

### Error: Dataset not found

Generate the dataset first:

```bash
python src/data_generator.py
```

## 8. Real-World Extension Ideas

- Use a public dataset such as UCI HAR Dataset.
- Read live mobile phone sensor values.
- Train deep learning models such as LSTM or 1D CNN.
- Build a simple web dashboard.
- Add calorie estimation after activity prediction.

## 9. KKRGENAI Contact

- Website: https://kkrgenaiinnovations.com/
- Email: info@kkrgenaiinnovations.com
- WhatsApp: +1 470-861-6312
- LinkedIn: https://www.linkedin.com/company/kkr-genai-innovations/about/

