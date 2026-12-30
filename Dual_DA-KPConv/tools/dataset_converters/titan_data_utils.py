import numpy as np

CLASSES = ("Impervious Ground", "Grass", "Building", "Tree", "Car", "Power Line", "Bare land")
FIELDS = ("x", "y", "z", "c1", "c2", "c3", "idw_c1", "idw_c2", "idw_c3",
          "nn_c1", "nn_c2", "nn_c3", "channel_info")


def extract_points(cloud):
    points = np.column_stack([cloud[field].astype(np.float32, copy=False) for field in FIELDS])
    return points, cloud["class"].astype(np.int64)
