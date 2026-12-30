import torch
from torch_points_kernels import ball_query as cuda_ball_query
from typing import Optional


def ball_query(
    radiu: float,
    sample_num: int,
    xyz: torch.Tensor,
    center_xyz: torch.Tensor,
    xyz_batch_cnt: Optional[torch.Tensor] = None,
    center_xyz_batch_cnt: Optional[torch.Tensor] = None,
):
    device = xyz.device

    if xyz_batch_cnt is not None and center_xyz_batch_cnt is not None:
        assert len(xyz_batch_cnt) == len(center_xyz_batch_cnt)
        batch_x = torch.zeros((xyz.shape[1]), dtype=torch.long, device=device)
        batch_y = torch.zeros((center_xyz.shape[1]), dtype=torch.long, device=device)
        cml_cnt1 = 0
        cml_cnt2 = 0
        for i in range(len(xyz_batch_cnt)):
            batch_x[cml_cnt1 : cml_cnt1 + xyz_batch_cnt[i].item()] = i
            batch_y[cml_cnt2 : cml_cnt2 + center_xyz_batch_cnt[i].item()] = i
            cml_cnt1 += xyz_batch_cnt[i].item()
            cml_cnt2 += center_xyz_batch_cnt[i].item()
        index, _ = cuda_ball_query(
            radiu,
            sample_num,
            xyz.squeeze(0).contiguous(),
            center_xyz.squeeze(0).contiguous(),
            "partial_dense",
            batch_x,
            batch_y,
        )

        index[index < 0] = xyz.shape[1]
        index = index.unsqueeze(0)
    else:
        index, _ = cuda_ball_query(radiu, sample_num, xyz, center_xyz)
        index[index < 0] = xyz.shape[1]
    return index.contiguous()
