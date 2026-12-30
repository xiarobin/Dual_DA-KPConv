from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import Tensor
from torch import nn as nn

from mmdet3d.registry import MODELS
from mmdet3d.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet3d.structures.det3d_data_sample import OptSampleList, SampleList
from mmdet3d.models.segmentors.encoder_decoder import EncoderDecoder3D
from scipy.spatial import KDTree


@MODELS.register_module()
class EncoderDecoder3D_P(EncoderDecoder3D):

    def __init__(
        self,
        backbone: ConfigType,
        decode_head: ConfigType,
        neck: OptConfigType = None,
        auxiliary_head: OptMultiConfig = None,
        loss_regularization: OptMultiConfig = None,
        train_cfg: OptConfigType = None,
        test_cfg: OptConfigType = None,
        data_preprocessor: OptConfigType = None,
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super(EncoderDecoder3D_P, self).__init__(
            backbone=backbone,
            decode_head=decode_head,
            neck=neck,
            auxiliary_head=auxiliary_head,
            loss_regularization=loss_regularization,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
        )

    def loss(
        self, batch_inputs_dict: dict, batch_data_samples: SampleList
    ) -> Dict[str, Tensor]:

        if self.train_cfg.get(
            "stack", True
        ):
            points = torch.stack(batch_inputs_dict["points"])
        else:
            points = batch_inputs_dict["points"]

        x = self.extract_feat(points)

        losses = dict()

        loss_decode = self._decode_head_forward_train(x, batch_data_samples)
        losses.update(loss_decode)

        if self.with_auxiliary_head:
            loss_aux = self._auxiliary_head_forward_train(x, batch_data_samples)
            losses.update(loss_aux)

        if self.with_regularization_loss:
            loss_regularize = self._loss_regularization_forward_train()
            losses.update(loss_regularize)

        return losses

    def slide_inference(self, point: Tensor, input_meta: dict, rescale: bool) -> Tensor:
        num_points = self.test_cfg.num_points
        block_size = self.test_cfg.block_size
        sample_rate = self.test_cfg.sample_rate
        use_normalized_coord = self.test_cfg.use_normalized_coord
        batch_size = self.test_cfg.batch_size * num_points

        patch_points, patch_idxs = self._sliding_patch_generation(
            point, num_points, block_size, sample_rate, use_normalized_coord
        )
        feats_dim = patch_points.shape[1]
        seg_logits = []

        for batch_idx in range(0, patch_points.shape[0], batch_size):
            batch_points = patch_points[batch_idx : batch_idx + batch_size]
            batch_points = batch_points.view(-1, num_points, feats_dim)
            if not self.train_cfg.get(
                "stack", True
            ):
                batch_points = [
                    batch_points[i, ...] for i in range(batch_points.shape[0])
                ]
            batch_seg_logit = self.encode_decode(
                batch_points, [input_meta] * batch_size
            )
            batch_seg_logit = batch_seg_logit.transpose(1, 2).contiguous()
            seg_logits.append(batch_seg_logit.view(-1, self.num_classes))

        seg_logits = torch.cat(seg_logits, dim=0)
        expand_patch_idxs = patch_idxs.unsqueeze(1).repeat(1, self.num_classes)
        preds = point.new_zeros((point.shape[0], self.num_classes)).scatter_add_(
            dim=0, index=expand_patch_idxs, src=seg_logits
        )
        count_mat = torch.bincount(patch_idxs)
        preds = preds / count_mat[:, None]

        return preds.transpose(0, 1)

    def voxel_sample(self, points, grid_size):
        is_tensor = False
        device = "cpu"
        if torch.is_tensor(points):
            device = points.device
            if device.type == "cuda":
                points = np.array(points.clone().cpu().detach())
            else:
                points = np.array(points.clone().detach())
            is_tensor = True
        idx = np.arange(points.shape[0])
        boundary_min = np.min(points, axis=0)
        boundary_max = np.max(points, axis=0)
        sample_voxel_size = [grid_size, grid_size, grid_size]
        voxel_nums = ((boundary_max - boundary_min) / sample_voxel_size + 1).astype(
            np.uint64
        )
        choices = np.zeros((voxel_nums[0] * voxel_nums[1] * voxel_nums[2]))
        voxel_nums[2] = voxel_nums[0] * voxel_nums[1]
        voxel_nums[1] = voxel_nums[0]
        voxel_nums[0] = 1
        voxel_indices = ((points - boundary_min) / sample_voxel_size).astype(np.uint64)
        voxel_indices = np.sum(voxel_indices * voxel_nums, axis=1)
        unique_indices = np.unique(voxel_indices)
        choices[voxel_indices] = idx
        choices = choices[unique_indices].astype(np.int64)
        if is_tensor:
            choices = torch.from_numpy(choices)
            if device != "cpu":
                choices = choices.to(device)

        return choices

    def _sliding_whole_patch_generation(
        self,
        points: Tensor,
        block_size: float,
        sample_rate: float,
        use_normalized_coord: bool = False,
        eps: float = 1e-3,
    ) -> Tuple[Tensor, Tensor]:
        device = points.device
        coords = points[:, :3]
        feats = points[:, 3:]

        coord_max = coords.max(0)[0]
        coord_min = coords.min(0)[0]
        stride = block_size * sample_rate
        num_grid_x = int(
            torch.ceil((coord_max[0] - coord_min[0] - block_size) / stride).item() + 1
        )
        num_grid_y = int(
            torch.ceil((coord_max[1] - coord_min[1] - block_size) / stride).item() + 1
        )

        num_grid_x, num_grid_y = max(1, num_grid_x), max(1, num_grid_y)
        patch_points, patch_idxs = [], []

        for idx_y in range(num_grid_y):
            s_y = coord_min[1] + idx_y * stride
            e_y = torch.min(s_y + block_size, coord_max[1])
            s_y = e_y - block_size
            for idx_x in range(num_grid_x):
                s_x = coord_min[0] + idx_x * stride
                e_x = torch.min(s_x + block_size, coord_max[0])
                s_x = e_x - block_size

                cur_min = torch.tensor([s_x, s_y, coord_min[2]]).to(device)
                cur_max = torch.tensor([e_x, e_y, coord_max[2]]).to(device)
                cur_choice = (
                    (coords >= cur_min - eps) & (coords <= cur_max + eps)
                ).all(dim=1)

                if not cur_choice.any():
                    continue

                cur_center = cur_min + block_size / 2.0
                point_idxs = torch.nonzero(cur_choice, as_tuple=True)[
                    0
                ]

                while point_idxs.shape[0] < min(self.test_cfg.num_points, coords.shape[0]):
                    cur_min -= self.test_cfg.window_expansion
                    cur_max += self.test_cfg.window_expansion
                    cur_choice = (
                        (coords >= cur_min - eps) & (coords <= cur_max + eps)
                    ).all(dim=1)
                    point_idxs = torch.nonzero(cur_choice, as_tuple=True)[0]

                choices = point_idxs[torch.randperm(point_idxs.shape[0])]

                point_batches = self._input_generation(
                    coords[choices],
                    cur_center,
                    coord_max,
                    feats[choices],
                    use_normalized_coord=use_normalized_coord,
                )

                patch_points.append(point_batches)
                patch_idxs.append(choices)

        return patch_points, patch_idxs

    def gridsample_slide_inference(self, point: Tensor, input_meta: dict) -> Tensor:
        grid_size = self.test_cfg.voxel_size

        shuffle_indexes = np.random.permutation(point.shape[0])
        point_shuffle = point[shuffle_indexes, :]
        choice = self.voxel_sample(point_shuffle[:, :3], grid_size)
        point_sub = point_shuffle[choice, :].contiguous()

        tree = KDTree(point_sub[:, :3].cpu().numpy())
        _, idx = tree.query(point[:, :3].cpu().numpy(), k=min(3, len(point_sub)))
        idx = torch.tensor(idx, device=point_sub.device, dtype=torch.long)

        block_size = self.test_cfg.block_size
        sample_rate = self.test_cfg.sample_rate
        use_normalized_coord = self.test_cfg.use_normalized_coord
        batch_size = self.test_cfg.batch_size

        patch_points, patch_idxs = self._sliding_whole_patch_generation(
            point_sub, block_size, sample_rate, use_normalized_coord
        )

        seg_logits = []

        for batch_idx in range(0, len(patch_points), batch_size):
            batch_points = patch_points[batch_idx : batch_idx + batch_size]
            batch_seg_logit = self.encode_decode(
                batch_points, [input_meta] * batch_size
            )
            batch_seg_logit = batch_seg_logit.transpose(1, 2).contiguous()
            seg_logits.append(batch_seg_logit.view(-1, self.num_classes))

        seg_logits = torch.cat(seg_logits, dim=0)
        patch_idxs = torch.cat(patch_idxs)
        expand_patch_idxs = patch_idxs.unsqueeze(1).repeat(1, self.num_classes)
        preds_sub = point_sub.new_zeros(
            (point_sub.shape[0], self.num_classes)
        ).scatter_add_(dim=0, index=expand_patch_idxs, src=seg_logits)
        count_mat = torch.bincount(patch_idxs)
        preds_sub = preds_sub / count_mat[:, None]

        del point, point_sub, patch_points, patch_idxs, expand_patch_idxs
        torch.cuda.empty_cache()

        preds_sub = preds_sub.half()
        preds = preds_sub[idx, :]
        if len(preds.shape) == 3:
            preds = torch.mean(preds, dim=-2)

        return preds.transpose(0, 1).contiguous()

    def inference(
        self, points: Tensor, batch_input_metas: List[dict], rescale: bool
    ) -> Tensor:
        assert self.test_cfg.mode in ["slide", "whole", "grid_slide"]
        if self.test_cfg.mode == "slide":
            seg_logit = torch.stack(
                [
                    self.slide_inference(point, input_meta, rescale)
                    for point, input_meta in zip(points, batch_input_metas)
                ],
                0,
            )
        elif self.test_cfg.mode == "grid_slide":
            seg_logit = torch.stack(
                [
                    self.gridsample_slide_inference(point, input_meta)
                    for point, input_meta in zip(points, batch_input_metas)
                ],
                0,
            )
        else:
            seg_logit = self.whole_inference(points, batch_input_metas, rescale)
        return seg_logit

    def predict(
        self,
        batch_inputs_dict: dict,
        batch_data_samples: SampleList,
        rescale: bool = True,
    ) -> SampleList:
        seg_logits_list = []
        batch_input_metas = []
        for data_sample in batch_data_samples:
            batch_input_metas.append(data_sample.metainfo)

        points = batch_inputs_dict["points"]
        for point, input_meta in zip(points, batch_input_metas):
            seg_logits = self.inference(point.unsqueeze(0), [input_meta], rescale)[0]
            seg_logits_list.append(seg_logits)

        return self.postprocess_result(seg_logits_list, batch_data_samples)

    def _forward(
        self, batch_inputs_dict: dict, batch_data_samples: OptSampleList = None
    ) -> Tensor:
        points = batch_inputs_dict["points"] if isinstance(batch_inputs_dict, dict) else batch_inputs_dict
        if self.train_cfg.get("stack", True):
            if not torch.is_tensor(points):
                points = torch.stack(points)
        elif torch.is_tensor(points):
            points = list(points.unbind(0))
        x = self.extract_feat(points)
        return self.decode_head.forward(x)
