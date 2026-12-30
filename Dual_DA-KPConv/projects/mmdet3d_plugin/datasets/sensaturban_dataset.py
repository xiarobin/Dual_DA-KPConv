from os import path as osp
from typing import Any, Callable, List, Optional, Tuple, Union

import numpy as np
from tqdm import tqdm

from mmdet3d.registry import DATASETS
from mmengine.fileio import get
from mmdet3d.datasets.seg3d_dataset import Seg3DDataset


@DATASETS.register_module()
class _SensatUrbanSegDataset(Seg3DDataset):
    METAINFO = {
        "classes": (
            "Ground",
            "Vegetation",
            "Building",
            "Wall",
            "Bridge",
            "Parking",
            "Rail",
            "Traffic Road",
            "Street Furniture",
            "Car",
            "Footpath",
            "Bike",
            "Water",
        ),
        "seg_valid_class_ids": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        "seg_all_class_ids": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        "palette": [
            [159, 159, 165],
            [175, 240, 0],
            [254, 0, 0],
            [0, 151, 0],
            [240, 139, 71],
            [10, 77, 252],
            [190, 0, 0],
            [159, 159, 165],
            [175, 240, 0],
            [254, 0, 0],
            [0, 151, 0],
            [159, 159, 165],
            [175, 240, 0],
        ],
    }

    def __init__(
        self,
        data_root: Optional[str] = None,
        ann_file: str = "",
        metainfo: Optional[dict] = None,
        data_prefix: dict = dict(
            pts="points", pts_instance_mask="", pts_semantic_mask=""
        ),
        pipeline: List[Union[dict, Callable]] = [],
        modality: dict = dict(use_lidar=True, use_camera=False),
        ignore_index: Optional[int] = None,
        scene_idxs: Optional[Union[np.ndarray, str]] = None,
        test_mode: bool = False,
        **kwargs
    ) -> None:
        super().__init__(
            data_root=data_root,
            ann_file=ann_file,
            metainfo=metainfo,
            data_prefix=data_prefix,
            pipeline=pipeline,
            modality=modality,
            ignore_index=ignore_index,
            scene_idxs=scene_idxs,
            test_mode=test_mode,
            **kwargs
        )

    def get_scene_idxs(self, scene_idxs: Union[np.ndarray, str, None]) -> np.ndarray:
        if not self.test_mode and scene_idxs is None:
            raise NotImplementedError(
                "please provide re-sampled scene indexes for training"
            )

        return super().get_scene_idxs(scene_idxs)

    def prepare_data(self, idx: int) -> dict:
        if not self.test_mode:
            data_info = self.get_data_info(idx)
            data_info["dataset"] = self
            if hasattr(self, "data_dict"):
                data_info["points"] = self.data_dict[
                    data_info["lidar_points"]["lidar_path"]
                ]
            return self.pipeline(data_info)
        else:
            return super().prepare_data(idx)


@DATASETS.register_module()
class SensatUrbanSegDataset(_SensatUrbanSegDataset):
    def __init__(
        self,
        data_root: Optional[str] = None,
        ann_files: str = "",
        metainfo: Optional[dict] = None,
        data_prefix: dict = dict(pts="points", pts_semantic_mask=""),
        pipeline: List[Union[dict, Callable]] = [],
        modality: dict = dict(use_lidar=True, use_camera=False),
        ignore_index: Optional[int] = None,
        scene_idxs: Optional[Union[np.ndarray, str]] = None,
        test_mode: bool = False,
        **kwargs
    ) -> None:
        ann_files = self._check_ann_files(ann_files)
        scene_idxs = self._check_scene_idxs(scene_idxs, len(ann_files))
        super().__init__(
            data_root=data_root,
            ann_file=ann_files[0],
            metainfo=metainfo,
            data_prefix=data_prefix,
            pipeline=pipeline,
            modality=modality,
            ignore_index=ignore_index,
            scene_idxs=scene_idxs[0],
            test_mode=test_mode,
            **kwargs
        )

        datasets = [
            _SensatUrbanSegDataset(
                data_root=data_root,
                ann_file=ann_files[i],
                metainfo=metainfo,
                data_prefix=data_prefix,
                pipeline=pipeline,
                modality=modality,
                ignore_index=ignore_index,
                scene_idxs=scene_idxs[i],
                test_mode=test_mode,
                **kwargs
            )
            for i in range(len(ann_files))
        ]
        self.load_dim = pipeline[0]["load_dim"]
        self.use_dim = pipeline[0]["use_dim"]
        if not self.test_mode:
            self.data_dict = {}
        self.data_list = []
        self.concat_data_list([dst.data_list for dst in datasets])

        if not self.test_mode and hasattr(self, "_set_group_flag"):
            self._set_group_flag()

    def loadPointFromPath(self):
        for path in tqdm(self.data_dict.keys()):
            pts_bytes = get(path)
            points = np.frombuffer(pts_bytes, dtype=np.float32)
            points = points.reshape(-1, self.load_dim)
            points = points[:, self.use_dim]
            self.data_dict[path] = points

    def concat_data_list(self, data_lists: List[List[dict]]) -> None:
        for data_list in data_lists:
            for data in data_list:
                self.data_list.append(data)
                data_path = data["lidar_points"]["lidar_path"]
                if not self.test_mode:
                    self.data_dict[data_path] = None
        if not self.test_mode:
            self.loadPointFromPath()

    @staticmethod
    def _duplicate_to_list(x: Any, num: int) -> list:
        return [x for _ in range(num)]

    def _check_ann_files(
        self, ann_file: Union[List[str], Tuple[str], str]
    ) -> List[str]:
        if not isinstance(ann_file, (list, tuple)):
            ann_file = self._duplicate_to_list(ann_file, 1)
        return ann_file

    def _check_scene_idxs(
        self,
        scene_idx: Union[str, List[Union[list, tuple, np.ndarray]], List[str], None],
        num: int,
    ) -> List[np.ndarray]:
        if scene_idx is None:
            return self._duplicate_to_list(scene_idx, num)
        if isinstance(scene_idx, str):
            return self._duplicate_to_list(scene_idx, num)
        if isinstance(scene_idx[0], str):
            return scene_idx
        if isinstance(scene_idx[0], (list, tuple, np.ndarray)):
            return scene_idx
        return self._duplicate_to_list(scene_idx, num)
