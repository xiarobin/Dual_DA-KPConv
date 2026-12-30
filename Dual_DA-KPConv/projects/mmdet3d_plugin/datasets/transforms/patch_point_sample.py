from typing import Optional, Tuple

import numpy as np

from mmdet3d.registry import TRANSFORMS
from mmdet3d.structures.points import BasePoints
from mmdet3d.datasets.transforms import IndoorPatchPointSample


@TRANSFORMS.register_module()
class PatchPointSample(IndoorPatchPointSample):

    def __init__(
        self,
        num_points: int,
        block_size: float,
        sample_type: str,
        sample_rate: Optional[float] = None,
        sample_voxel_size: Optional[float] = None,
        ignore_index: Optional[int] = None,
        use_normalized_coord: bool = False,
        num_try: int = 10,
        enlarge_size: float = 0.0,
        min_unique_num: Optional[int] = None,
        eps: float = 1e-2,
    ) -> None:
        super(PatchPointSample, self).__init__(
            num_points=num_points,
            block_size=block_size,
            sample_rate=sample_rate,
            ignore_index=ignore_index,
            use_normalized_coord=use_normalized_coord,
            num_try=num_try,
            enlarge_size=enlarge_size,
            min_unique_num=min_unique_num,
            eps=eps,
        )

        self.sample_type = sample_type
        self.sample_voxel_size = sample_voxel_size

    def _patch_points_sampling(
        self, points: BasePoints, sem_mask: np.ndarray
    ) -> Tuple[BasePoints, np.ndarray]:
        coords = points.coord.numpy()
        attributes = points.tensor[:, 3:].numpy()
        attribute_dims = points.attribute_dims
        point_type = type(points)

        coord_max = np.amax(coords, axis=0)
        coord_min = np.amin(coords, axis=0)

        point_idxs = None
        for _ in range(self.num_try):
            cur_center = coords[np.random.choice(coords.shape[0])]

            cur_max = cur_center + np.array(
                [self.block_size / 2.0, self.block_size / 2.0, 0.0]
            )
            cur_min = cur_center - np.array(
                [self.block_size / 2.0, self.block_size / 2.0, 0.0]
            )
            cur_max[2] = coord_max[2]
            cur_min[2] = coord_min[2]
            min_ = cur_min - self.enlarge_size
            max_ = cur_max + self.enlarge_size
            cur_choice = (
                (coords[:, 0] >= min_[0])
                & (coords[:, 0] <= max_[0])
                & (coords[:, 1] >= min_[1])
                & (coords[:, 1] <= max_[1])
                & (coords[:, 2] >= min_[2])
                & (coords[:, 2] <= max_[2])
            )
            if not cur_choice.any():
                continue

            if self.sample_type == "VoxelSp" and np.sum(cur_choice) < self.num_points:
                continue

            cur_coords = coords[cur_choice, :]
            cur_sem_mask = sem_mask[cur_choice]
            point_idxs = np.where(cur_choice)[0]
            min_ = cur_min - self.eps
            max_ = cur_max + self.eps
            mask = (
                (cur_coords[:, 0] >= min_[0])
                & (cur_coords[:, 0] <= max_[0])
                & (cur_coords[:, 1] >= min_[1])
                & (cur_coords[:, 1] <= max_[1])
                & (cur_coords[:, 2] >= min_[2])
                & (cur_coords[:, 2] <= max_[2])
            )

            if self.min_unique_num is None:
                vidx = np.ceil(
                    (cur_coords[mask, :] - cur_min)
                    / (cur_max - cur_min)
                    * np.array([31.0, 31.0, 62.0])
                )
                vidx = np.unique(
                    vidx[:, 0] * 31.0 * 62.0 + vidx[:, 1] * 62.0 + vidx[:, 2]
                )
                flag1 = len(vidx) / 31.0 / 31.0 / 62.0 >= 0.02
            else:
                flag1 = mask.sum() >= self.min_unique_num

            if self.ignore_index is None:
                flag2 = True
            else:
                flag2 = (
                    np.sum(cur_sem_mask != self.ignore_index) / len(cur_sem_mask) >= 0.7
                )

            if flag1 and flag2:
                break

        if point_idxs is None:
            raise ValueError("No valid patch found. Check block_size and num_points.")
        assert self.sample_type in ["RandomSp", "VoxelSp", "FarthestPointSp"]
        if self.sample_type == "RandomSp":
            if point_idxs.size >= self.num_points:
                choices = np.random.choice(point_idxs, self.num_points, replace=False)
            else:
                dup = np.random.choice(
                    point_idxs.size, self.num_points - point_idxs.size
                )
                idx_dup = np.concatenate([np.arange(point_idxs.size), np.array(dup)], 0)
                choices = point_idxs[idx_dup]
        elif self.sample_type == "VoxelSp":
            points = coords[point_idxs, :]
            boundary_min = np.min(points, axis=0)
            boundary_max = np.max(points, axis=0)
            voxel_nums = (
                (boundary_max - boundary_min) / self.sample_voxel_size + 1
            ).astype(np.int64)
            choices = np.zeros((voxel_nums[0] * voxel_nums[1] * voxel_nums[2]))
            voxel_nums[2] = voxel_nums[0] * voxel_nums[1]
            voxel_nums[1] = voxel_nums[0]
            voxel_nums[0] = 1
            voxel_indices = ((points - boundary_min) / self.sample_voxel_size).astype(
                np.int64
            )
            voxel_indices = np.sum(voxel_indices * voxel_nums, axis=1)
            shuffle_indexes = np.random.permutation(voxel_indices.shape[0])
            voxel_indices = voxel_indices[shuffle_indexes]
            point_idxs = point_idxs[shuffle_indexes]

            unique_indices = np.unique(voxel_indices)
            choices[voxel_indices] = point_idxs
            choices = choices[unique_indices].astype(np.int64)

        elif self.sample_type == "FarthestPointSp":
            pass
        else:
            choices = point_idxs

        points = self._input_generation(
            coords[choices],
            cur_center,
            coord_max,
            attributes[choices],
            attribute_dims,
            point_type,
        )
        return points, choices
