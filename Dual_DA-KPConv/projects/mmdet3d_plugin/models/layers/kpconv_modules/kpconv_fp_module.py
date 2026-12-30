from typing import List

import torch
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule
from torch import Tensor
from torch import nn as nn
from mmdet3d.utils import ConfigType, OptMultiConfig

from my_tools.knn import knn
from my_tools.gather import gather


class KPConvFPModule(BaseModule):

    def __init__(
        self,
        mlp_channels: List[int],
        norm_cfg: ConfigType = dict(type="BN1d"),
        act_cfg: ConfigType = dict(type="LeakyReLU"),
        init_cfg: OptMultiConfig = None,
    ) -> None:
        super(KPConvFPModule, self).__init__(init_cfg=init_cfg)
        self.mlps = nn.Sequential()
        for i in range(len(mlp_channels) - 1):
            self.mlps.add_module(
                f"layer{i}",
                ConvModule(
                    mlp_channels[i],
                    mlp_channels[i + 1],
                    kernel_size=1,
                    stride=1,
                    conv_cfg=dict(type="Conv1d"),
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg,
                ),
            )

    def _knn_query(self, target_points, source_points):
        idx = knn(1, source_points, target_points, False).transpose(1, 2).contiguous()
        return idx

    def _len2pre_sum(self, patch_len):
        patch_len_pre_sum = [0]
        for l in patch_len:
            patch_len_pre_sum.append(patch_len_pre_sum[-1] + l)
        return patch_len_pre_sum

    def _batch_knn_query(self, target_points, source_points, target_len, source_len):
        idx = knn(1, target_points, source_points, target_len, source_len)
        return idx

    def forward(
        self,
        target: Tensor,
        source: Tensor,
        target_feats: Tensor,
        source_feats: Tensor,
        target_len: List[Tensor] = None,
        source_len: List[Tensor] = None,
    ) -> Tensor:
        idx = self._batch_knn_query(source, target, source_len, target_len)
        upsample_feats = gather(source_feats, idx, True)
        upsample_feats = upsample_feats.squeeze(-1)
        upsample_feats = torch.cat([upsample_feats, target_feats], dim=1)

        return self.mlps(upsample_feats)
