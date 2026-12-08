import numpy as np
import pandas as pd
import torch

def build_sensor_graph(k=4):
    sensors = pd.read_csv("data/sensor_metadata.csv").sort_values("index")
    assert sensors["index"].to_numpy().tolist() == list(range(207))

    latitude = sensors["latitude"].to_numpy()
    longitude = sensors["longitude"].to_numpy()

#adjusts the long so its on a similar scale as lat
    points = np.column_stack((latitude,longitude*np.cos(np.radians(latitude.mean()))))
    distances = ((points[:, None, :]-points[None,:,:])**2).sum(axis=2)

    adjacency = np.zeros((207,207), dtype=np.float32)
    nearest = np.argsort(distances, axis=1)[:,:k+1]

    for sensor, neighbors in enumerate(nearest):
        adjacency[sensor, neighbors] = 1.0
        adjacency[sensor,sensor] = 1.0

    return torch.from_numpy(adjacency)
