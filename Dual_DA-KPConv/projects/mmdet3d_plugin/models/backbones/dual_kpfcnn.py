from typing import List, Tuple
import torch
from torch import Tensor
from torch import nn as nn

from mmdet3d.registry import MODELS
from my_tools.knn import knn

from mmdet3d.utils import ConfigType
from projects.mmdet3d_plugin.models.layers.kpconv_modules import (
    KPConvBlock,
    KPResNetBlock,
)
from projects.mmdet3d_plugin.models.backbones.kpfcnn import KPFCNNBackbone


@MODELS.register_module()
class Dual_KPFCNNBackbone(KPFCNNBackbone):

    def __init__(
        self,
        in_channels_spa: int,
        in_channels_spe: int,
        kernel_size: int,
        k_neighbor: int,
        kpconv_channels: List[List[int]],
        neck_k_neighbor: int,
        spa_used: bool,
        sample_method: str,
        query_method: str,
        voxel_size: List[float],
        radius: List[float],
        norm_cfg: ConfigType,
        act_cfg: ConfigType,
    ):
        super(Dual_KPFCNNBackbone, self).__init__(
            in_channels=in_channels_spa,
            kernel_size=kernel_size,
            k_neighbor=k_neighbor,
            kpconv_channels=kpconv_channels,
            spa_used=spa_used,
            sample_method=sample_method,
            query_method=query_method,
            voxel_size=voxel_size,
            radius=radius,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

        self.kpconvs_0 = self.kpconvs
        self.kpconvs_1 = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.channel_list[0] = [in_channels_spe]
        self.neck_k_neighbor = neck_k_neighbor
        for i in range(1, len(self.channel_list)):
            for j in range(len(self.channel_list[i])):
                if j == 0:
                    if i == 1:
                        self.kpconvs_1.append(
                            KPConvBlock(
                                kernel_size,
                                self.channel_list[i - 1][-1],
                                self.channel_list[i][j],
                                radius[i - 1] if radius else radius,
                                norm_cfg=norm_cfg,
                                act_cfg=act_cfg,
                            )
                        )
                    else:
                        self.kpconvs_1.append(
                            KPResNetBlock(
                                kernel_size,
                                self.channel_list[i - 1][-1],
                                self.channel_list[i][j],
                                radius[i - 1] if radius else radius,
                                strided=False,
                                norm_cfg=norm_cfg,
                                act_cfg=act_cfg,
                            )
                        )
                else:
                    self.kpconvs_1.append(
                        KPResNetBlock(
                            kernel_size,
                            self.channel_list[i][j - 1],
                            self.channel_list[i][j],
                            radius[i - 1] if radius else radius,
                            strided=(
                                True if j == len(self.channel_list[i]) - 1 else False
                            ),
                            norm_cfg=norm_cfg,
                            act_cfg=act_cfg,
                        )
                    )

    def _neck_knn_query(self, points, length=None):
        idx_neck = []
        for i in range(len(points)):
            idx = knn(
                self.neck_k_neighbor,
                points[i],
                points[i],
                length[i] if "grid" in self.sample_method else None,
                length[i] if "grid" in self.sample_method else None,
            )
            if "grid" in self.sample_method:
                idx.unsqueeze(0).contiguous()
            idx_neck.append(idx)

        return idx_neck

    def forward(self, inputs) -> Tuple[Tensor]:
        if "grid" in self.sample_method:
            self.patch_len = [x.shape[0] for x in inputs]
            inputs = torch.cat(inputs).unsqueeze(0)

        points, features = self._split_point_feats(inputs)

        points_downsample, length_downsample = self.sample(points)

        idx_self, idx_downsample = self.query(points_downsample, length_downsample)
        idx_self_neck = self._neck_knn_query(points_downsample, length_downsample)

        layer_num = 0
        feature_spa = features[:, 3:, :]
        feature_spe = features[:, :3, :]
        feature_spa_set = []
        feature_spe_set = []
        for i in range(len(self.kpconv_channels)):
            for j in range(len(self.kpconv_channels[i])):
                if (
                    j != len(self.kpconv_channels[i]) - 1
                    or i == len(self.kpconv_channels) - 1
                ):
                    _, feature_spa, _ = self.kpconvs_0[layer_num](
                        points_downsample[i],
                        feature_spa,
                        points_downsample[i],
                        idx_self[i],
                    )
                    _, feature_spe, _ = self.kpconvs_1[layer_num](
                        points_downsample[i],
                        feature_spe,
                        points_downsample[i],
                        idx_self[i],
                    )
                else:
                    feature_spa_set.append(feature_spa)
                    feature_spe_set.append(feature_spe)

                    _, feature_spa, _ = self.kpconvs_0[layer_num](
                        points_downsample[i],
                        feature_spa,
                        points_downsample[i + 1],
                        idx_downsample[i],
                    )
                    _, feature_spe, _ = self.kpconvs_1[layer_num](
                        points_downsample[i],
                        feature_spe,
                        points_downsample[i + 1],
                        idx_downsample[i],
                    )
                layer_num += 1
        feature_spa_set.append(feature_spa)
        feature_spe_set.append(feature_spe)

        out = dict(
            points=points_downsample,
            spa_feature=feature_spa_set,
            spe_feature=feature_spe_set,
            length=length_downsample,
            self_index=idx_self_neck,
        )
        return out
