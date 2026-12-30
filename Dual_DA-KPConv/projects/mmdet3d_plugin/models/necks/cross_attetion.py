from mmengine.model import BaseModule
import torch
import numpy as np
from torch import nn as nn
from typing import Dict, Optional
from mmcv.cnn import ConvModule

from mmdet3d.registry import MODELS
from my_tools.gather import gather


@MODELS.register_module()
class VectorCrossAttentionNeck(BaseModule):
    def __init__(self, input_dims, share_planes):
        super(VectorCrossAttentionNeck, self).__init__()
        assert len(input_dims) == len(share_planes)
        self.input_dims = input_dims
        self.spa_MHA = nn.ModuleList()
        self.spe_MHA = nn.ModuleList()

        for i in range(len(input_dims)):
            self.spa_MHA.append(PointTransformerLayer(input_dims[i], share_planes[i]))
            self.spe_MHA.append(PointTransformerLayer(input_dims[i], share_planes[i]))

    def _extract_feature(self, inputs):
        coord = inputs["points"]
        spa_feat = inputs.pop("spa_feature")
        spe_feat = inputs.pop("spe_feature")
        neighbor_indices = inputs["self_index"]

        return coord, spa_feat, spe_feat, neighbor_indices

    def forward(self, inputs):
        coord, spa, spe, neighbor_indices = self._extract_feature(inputs)
        fusion_feature = []

        for i in range(len(self.input_dims)):
            spa_feature = self.spa_MHA[i](coord[i], spa[i], spe[i], neighbor_indices[i])
            spe_feature = self.spe_MHA[i](coord[i], spe[i], spa[i], neighbor_indices[i])
            spa_feature = spa[i] + spa_feature
            spe_feature = spe[i] + spe_feature
            fusion_feature.append(torch.cat([spa_feature, spe_feature], dim=1))
        inputs["features"] = fusion_feature

        return inputs


class PointTransformerLayer(nn.Module):
    def __init__(self, in_planes, share_planes):
        super().__init__()
        out_planes = in_planes
        self.mid_planes = mid_planes = out_planes // 1
        self.out_planes = out_planes
        self.share_planes = share_planes
        self.linear_q = nn.Conv1d(in_planes, mid_planes, 1)
        self.linear_k = nn.Conv1d(in_planes, mid_planes, 1)
        self.linear_v = nn.Conv1d(in_planes, out_planes, 1)
        self.linear_p = nn.Sequential(
            nn.Conv2d(3, 3, 1),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True),
            nn.Conv2d(3, out_planes, 1),
        )
        self.linear_w = nn.Sequential(
            nn.BatchNorm2d(mid_planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_planes, mid_planes // share_planes, 1),
            nn.BatchNorm2d(mid_planes // share_planes),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_planes // share_planes, out_planes // share_planes, 1),
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, coord, q, k, neighbor_indices) -> torch.Tensor:
        x_q, x_k, x_v = self.linear_q(q), self.linear_k(k), self.linear_v(q)
        p_r = gather(
            coord.permute(0, 2, 1).contiguous(), neighbor_indices, True
        )
        x_k = gather(x_k, neighbor_indices, True)
        x_v = gather(x_v, neighbor_indices, True)

        p_r = self.linear_p(p_r)

        tem_p = p_r
        w = x_k - x_q.unsqueeze(-1) + tem_p
        w = self.linear_w(w)

        w = self.softmax(w)
        b, c, n, nsample = x_v.shape
        w = w.permute(0, 2, 3, 1)
        x_v = x_v.permute(0, 2, 3, 1)
        p_r = p_r.permute(0, 2, 3, 1)
        s = self.share_planes
        x = (
            ((x_v + p_r).view(b, n, nsample, s, c // s) * w.unsqueeze(3))
            .sum(2)
            .view(b, n, c)
        )
        return x.permute(0, 2, 1).contiguous()
