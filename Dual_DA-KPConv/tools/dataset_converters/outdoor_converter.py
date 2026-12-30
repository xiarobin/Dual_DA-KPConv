from pathlib import Path

import numpy as np

from . import sensaturban_data_utils, titan_data_utils
from .ply import read_ply
from .update_infos_to_v2 import save_scene_info


def create_outdoor_info_file(data_path, pkl_prefix, num_points, scenes=None, sampling_divisor=None, voxel_size=None):
    root = Path(data_path)
    source = root / "origin_data"
    available = {path.stem: path for path in sorted(source.glob("*.ply")) if path.is_file()}
    if not available:
        raise FileNotFoundError(f"No PLY files found in {source}")
    selected = list(available) if scenes is None else list(dict.fromkeys(scenes))
    missing = [name for name in selected if name not in available]
    if missing:
        raise ValueError(f"Unknown scenes in {source}: {', '.join(missing)}")
    converter = {"titan": titan_data_utils, "sensaturban": sensaturban_data_utils}[pkl_prefix]
    options = {} if voxel_size is None else {"voxel_size": voxel_size}
    arrays = root / f"{pkl_prefix}_data"
    for folder in (arrays, root / "points", root / "semantic_mask", root / "seg_info"):
        folder.mkdir(parents=True, exist_ok=True)
    for name in selected:
        points, labels = converter.extract_points(read_ply(available[name]), **options)
        n_classes = len(converter.CLASSES)
        if labels.min() < 0 or labels.max() >= n_classes:
            raise ValueError(f"{name}: expected class indices from 0 to {n_classes - 1}")
        counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
        weights = (1.0 / np.log(1.2 + counts / counts.sum())).astype(np.float32)
        repeats = len(labels) // num_points
        if sampling_divisor is not None:
            repeats //= sampling_divisor
        indices = np.zeros(max(1, repeats), dtype=np.int32)
        np.save(arrays / f"{name}_point.npy", points)
        np.save(arrays / f"{name}_sem_label.npy", labels)
        points.tofile(root / "points" / f"{name}.bin")
        labels.tofile(root / "semantic_mask" / f"{name}.bin")
        np.save(root / "seg_info" / f"{name}_resampled_scene_idxs.npy", indices)
        np.save(root / "seg_info" / f"{name}_label_weight.npy", weights)
        save_scene_info(root, pkl_prefix, name, converter.CLASSES, points.shape[1])
        print(f"{name}: {len(labels)} points")
        del points, labels
