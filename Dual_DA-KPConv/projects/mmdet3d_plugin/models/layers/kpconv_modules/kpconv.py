# Adapted from https://github.com/HuguesTHOMAS/KPConv-PyTorch
import math
import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional
from torch import Tensor

from .kernel_points import load_kernels
from mmcv.cnn import ConvModule
from mmcv.cnn.bricks.activation import build_activation_layer
from mmcv.cnn.bricks.norm import build_norm_layer
from my_tools.gather import gather


class KPConv(nn.Module):
    def __init__(
        self,
        kernel_size: int,
        input_dim: int,
        output_dim: int,
        radius: int = None,
        dimension: int = 3,
        bias: bool = False,
        inf=1e6,
        eps=1e-9,
    ):
        super(KPConv, self).__init__()

        self.kernel_size = kernel_size
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.radius = radius
        self.dimension = dimension
        self.has_bias = bias

        self.inf = inf
        self.eps = eps

        self.weights = nn.Parameter(
            torch.zeros(self.kernel_size, input_dim, output_dim)
        )
        if self.has_bias:
            self.bias = nn.Parameter(torch.zeros(self.output_dim))

        self._reset_parameters()

        self.register_buffer("kernel_points", self._initialize_kernel_points())

    def _reset_parameters(self):
        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))
        if self.has_bias:
            nn.init.zeros_(self.bias)

    def _initialize_kernel_points(self):
        if self.radius:
            kernel_points = load_kernels(
                self.radius, self.kernel_size, dimension=self.dimension, fixed="center"
            )
        else:
            kernel_points = load_kernels(
                1, self.kernel_size, dimension=self.dimension, fixed="center"
            )
        return torch.from_numpy(kernel_points).float()

    def forward(
        self, points_xyz, features, center_xyz, neighbor_indices
    ) -> Tuple[Tensor]:

        features_trans = features.transpose(1, 2).contiguous()
        points = torch.cat([points_xyz, features_trans], dim=-1)
        shadow_point = torch.zeros_like(points[:, :1, :])
        shadow_point -= 1e3
        points = torch.cat([points, shadow_point], dim=1)
        neighbors = gather(points, neighbor_indices)

        neighbors_xyz = (
            neighbors[:, :3, ...].permute(0, 2, 3, 1).contiguous()
        )
        neighbors_feats = (
            neighbors[:, 3:, ...].permute(0, 2, 3, 1).contiguous()
        )

        neighbors_xyz = neighbors_xyz - center_xyz.unsqueeze(2)
        dist = torch.sqrt(torch.sum(neighbors_xyz**2, dim=3)).clone()
        dist[dist > 100] = 0
        m_dist = torch.max(dist, dim=2, keepdim=True)[0]

        if self.radius is not None:
            m_dist = torch.clamp(m_dist, min=self.radius)

        kernel_points = self.kernel_points

        kernel_points = kernel_points[None, None, :, :] * m_dist[:, :, :, None]
        differences = neighbors_xyz.unsqueeze(3) - kernel_points.unsqueeze(2)

        sq_distances = torch.sum(differences**2, dim=4)

        neighbor_weights = torch.clamp(
            1 - torch.sqrt(sq_distances) / (m_dist.unsqueeze(-1) / 2.1 + 1e-5),
            min=0.0,
        )

        mask_ = torch.sum(neighbor_weights, dim=2)
        mask = torch.sum(torch.gt(mask_, 1e-5), dim=-1, keepdim=False)
        mask = torch.clamp(mask, min=1.0)

        neighbor_weights = torch.transpose(neighbor_weights, 2, 3)

        weighted_feats = torch.matmul(neighbor_weights, neighbors_feats)

        weighted_feats = weighted_feats.permute(0, 2, 1, 3).contiguous()

        kernel_outputs = torch.matmul(weighted_feats, self.weights)

        output_feats = torch.sum(kernel_outputs, dim=1, keepdim=False)

        output_feats = output_feats / (mask.unsqueeze(-1))
        return output_feats.permute(0, 2, 1).contiguous()

    def __repr__(self):
        repr_str = self.__class__.__name__ + "("
        repr_str += "kernel_size: {}, input_dim: {}, output_dim: {}, bias: {}".format(
            self.kernel_size, self.input_dim, self.output_dim, self.has_bias
        )
        repr_str += ")"
        return repr_str


class KPConvBlock(nn.Module):
    def __init__(
        self,
        kernel_size,
        input_dim,
        output_dim,
        radius=None,
        norm_cfg: Optional[Dict] = dict(type="BN1d"),
        act_cfg: Optional[Dict] = dict(type="ReLU"),
    ):
        super(KPConvBlock, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.radius = radius

        self.KPConv = KPConv(
            kernel_size,
            input_dim,
            output_dim,
            radius,
            bias=False,
        )
        self.norm_name, self.norm_layer = build_norm_layer(norm_cfg, output_dim)
        self.leaky_relu = build_activation_layer(act_cfg)

    def forward(self, points_xyz, features, center_xyz, neighbor_indices):
        x = self.KPConv(points_xyz, features, center_xyz, neighbor_indices)
        x = self.norm_layer(x)
        x = self.leaky_relu(x)

        return points_xyz, x, center_xyz


class KPResNetBlock(nn.Module):
    def __init__(
        self,
        kernel_size,
        input_dim,
        output_dim,
        radius=None,
        strided=False,
        norm_cfg: Optional[Dict] = dict(type="BN1d"),
        act_cfg: Optional[Dict] = dict(type="ReLU"),
    ):
        super(KPResNetBlock, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.strided = strided
        self.radius = radius

        hidden_dim = output_dim // 4

        if input_dim != hidden_dim:
            self.unary1 = ConvModule(
                input_dim,
                hidden_dim,
                kernel_size=1,
                stride=1,
                bias=False,
                conv_cfg=dict(type="Conv1d"),
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
            )
        else:
            self.unary1 = nn.Identity()

        self.KPConv = KPConv(
            kernel_size,
            hidden_dim,
            hidden_dim,
            radius,
            bias=False,
        )
        self.norm_name, self.norm_layer = build_norm_layer(norm_cfg, hidden_dim)

        self.unary2 = ConvModule(
            hidden_dim,
            output_dim,
            kernel_size=1,
            stride=1,
            bias=False,
            conv_cfg=dict(type="Conv1d"),
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
        )

        if input_dim != output_dim:
            self.unary_shortcut = ConvModule(
                input_dim,
                output_dim,
                kernel_size=1,
                stride=1,
                bias=False,
                conv_cfg=dict(type="Conv1d"),
                norm_cfg=norm_cfg,
                act_cfg=act_cfg,
            )
        else:
            self.unary_shortcut = nn.Identity()

        self.leaky_relu = build_activation_layer(act_cfg)

    def _maxpool(self, features, neighbor_indices):
        features = torch.cat(
            [features, torch.zeros_like(features[:, :, :1]) - 1e4], dim=2
        )
        neighbor_features = gather(features, neighbor_indices, True)
        return neighbor_features.max(dim=-1)[0]

    def forward(
        self,
        points_xyz,
        features,
        center_xyz,
        neighbor_indices,
    ):
        x = self.unary1(features)
        x = self.KPConv(points_xyz, x, center_xyz, neighbor_indices)
        x = self.norm_layer(x)
        x = self.leaky_relu(x)
        x = self.unary2(x)

        if self.strided:
            shortcut = self._maxpool(features, neighbor_indices)
        else:
            shortcut = features
        shortcut = self.unary_shortcut(shortcut)

        x = x + shortcut
        x = self.leaky_relu(x)

        return points_xyz, x, center_xyz
