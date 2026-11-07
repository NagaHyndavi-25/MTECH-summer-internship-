from pathlib import Path
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "sample_weather.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "temperature_c", "humidity_pct", "pressure_hpa",
    "wind_speed_kmh", "cloud_cover_pct", "rainfall_mm"
]
TARGET = "thunderstorm"

def main():
    data = pd.read_csv(DATA_PATH)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = data[required].apply(pd.to_numeric, errors="coerce").dropna()
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target 'thunderstorm' must contain only 0 and 1.")
    if data[TARGET].nunique() < 2:
        raise ValueError("Training data must contain both target classes.")

    X, y = data[FEATURES], data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250, max_depth=10, min_samples_split=4,
        class_weight="balanced", random_state=42
    )

    mlflow.set_experiment("thunderstorm-forecasting")
    with mlflow.start_run(run_name="random-forest-baseline"):
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
        }
        mlflow.log_params({
            "model": "RandomForestClassifier",
            "n_estimators": 250,
            "max_depth": 10,
            "test_size": 0.2,
            "random_state": 42
        })
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="random_forest_model")

        joblib.dump(model, MODEL_DIR / "thunderstorm_model.joblib")
        (MODEL_DIR / "features.json").write_text(json.dumps(FEATURES, indent=2))

        print("Evaluation metrics")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")
        print("\nConfusion matrix:")
        print(confusion_matrix(y_test, predictions))
        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))
        print("\nSaved model to models/thunderstorm_model.joblib")
        print("MLflow run logged successfully.")

if __name__ == "__main__":
    main()
