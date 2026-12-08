from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sensor_graph import build_sensor_graph
from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions


def make_features(X: np.ndarray, sensor: int, neighbors: np.ndarray) -> np.ndarray:
    own = np.nan_to_num(X[:, :, sensor], nan=0.0)
    nearby = X[:, :, neighbors]

    # Use only neighbors whose past readings are available.
    available = np.isfinite(nearby).all(axis=1)
    nearby_safe = np.nan_to_num(nearby, nan=0.0)
    nearby_sum = np.where(
        available[:, None, :], nearby_safe, 0.0
    ).sum(axis=2)
    count = np.maximum(available.sum(axis=1, keepdims=True), 1)
    nearby_average = nearby_sum / count

    return np.concatenate((own, nearby_average), axis=1)


def neighbor_lists(k: int = 4) -> list[np.ndarray]:
    graph = build_sensor_graph(k=k).numpy()
    return [
        np.flatnonzero(graph[sensor]).astype(int)[
            np.flatnonzero(graph[sensor]) != sensor
        ]
        for sensor in range(graph.shape[0])
    ]


def fit_models(train: dict, neighbors: list[np.ndarray]) -> list[LinearRegression]:
    models = []
    for sensor, nearby in enumerate(neighbors):
        rows = train["valid_mask"][:, sensor]
        features = make_features(train["X"], sensor, nearby)
        model = LinearRegression()
        model.fit(features[rows], train["Y"][rows, :, sensor])
        models.append(model)
    return models


def predict(models: list[LinearRegression], data: dict,
            neighbors: list[np.ndarray]) -> np.ndarray:
    X = data["X"]
    predictions = np.empty((len(X), 12, X.shape[2]), dtype=np.float32)

    for sensor, model in enumerate(models):
        features = make_features(X, sensor, neighbors[sensor])
        predictions[:, :, sensor] = model.predict(features)

    return predictions


def main() -> None:
    train = load_split("train")
    neighbors = neighbor_lists(k=4)
    models = fit_models(train, neighbors)

    val = load_split("validation")
    val_predictions = predict(models, val, neighbors)
    print("Linear regression with nearby sensor speeds:")
    evaluate_predictions(val_predictions)


if __name__ == "__main__":
    main()