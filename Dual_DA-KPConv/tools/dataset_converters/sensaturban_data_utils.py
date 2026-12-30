import numpy as np

CLASSES = ("Ground", "Vegetation", "Building", "Wall", "Bridge", "Parking", "Rail",
           "Traffic Road", "Street Furniture", "Car", "Footpath", "Bike", "Water")
FIELDS = ("x", "y", "z", "red", "green", "blue")


def voxel_sample(points, grid_size):
    cells = ((points - points.min(axis=0)) / np.full(3, grid_size, dtype=np.float64)).astype(np.int64)
    nx, ny, _ = cells.max(axis=0) + 1
    keys = cells[:, 0] + nx * (cells[:, 1] + ny * cells[:, 2])
    _, last = np.unique(keys[::-1], return_index=True)
    return len(keys) - 1 - last


def extract_points(cloud, voxel_size=None):
    points = np.column_stack([cloud[field].astype(np.float32, copy=False) for field in FIELDS])
    points[:, 3:] /= 255.0
    labels = cloud["class"].astype(np.int64)
    if voxel_size is None:
        return points, labels
    idx = voxel_sample(points[:, :3], voxel_size)
    return points[idx], labels[idx]
