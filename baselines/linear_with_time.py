from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions
from starter_code.create_submission import build_submission



def make_time_features(timestamps: np.ndarray) -> np.ndarray:
    times = pd.DatetimeIndex(timestamps)
    minutes = times.hour*60 +times.minute
    angle = 2*np.pi*minutes/1440

    return np.column_stack((
        np.sin(angle),
        np.cos(angle),
        np.sin(2*angle),
        np.cos(2*angle),
        (times.day_of_week >=5).astype(float),
    )).astype(np.float32)

def fit_models(train: dict) -> list[LinearRegression]:
    X,Y,valid = train["X"], train["Y"], train["valid_mask"]
    time_features = make_time_features(train["timestamps"])
    models=[]

    for sensor in range(X.shape[2]):
        rows = valid[:, sensor]
        features = np.concatenate((X[rows,:,sensor],time_features[rows]), axis=1)
        model = LinearRegression()
        model.fit(features,Y[rows,:,sensor])
        models.append(model)

    return models

def predict(models: list[LinearRegression], data: dict) -> np.ndarray:
    X = np.nan_to_num(data["X"], nan=0.0)
    time_features = make_time_features(data["timestamps"])
    predictions = np.empty((len(X),12,X.shape[2]),dtype=np.float32)

    for sensor, model in enumerate(models):
        features = np.concatenate((X[:,:,sensor],time_features), axis=1)
        predictions[:,:,sensor] = model.predict(features)

    return predictions

def main() -> None:
    train = load_split("train")
    models = fit_models(train)

    val = load_split("validation")
    val_predictions = predict(models, val)
    print("linear reggression with time features")
    evaluate_predictions(val_predictions)

    test = load_split("test_features")
    test_predictions = predict(models, test)
    build_submission(test_predictions, out_path="baseline_time_submission.csv")

if __name__ =="__main__":
    main()
