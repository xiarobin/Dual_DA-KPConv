import torch
import points_query


def knn(k, xyz, center_xyz, length=None, length_center=None):
    device = center_xyz.device

    if length is not None and length_center is not None:
        assert len(length) == len(length_center)
        cum_l = 0
        cum_cl = 0
        b, m, _ = center_xyz.shape
        index = torch.zeros((b, m, k), dtype=torch.long, device=device)
        dist = torch.zeros((b, m, k), dtype=torch.float32, device=device)
        for i in range(len(length)):
            points_query.knn_query(
                k,
                xyz[:, cum_l : cum_l + length[i].item(), :],
                center_xyz[:, cum_cl : cum_cl + length_center[i].item(), :],
                index[:, cum_cl : cum_cl + length_center[i].item(), :],
                dist[:, cum_cl : cum_cl + length_center[i].item(), :],
            )
            index[:, cum_cl : cum_cl + length_center[i].item(), :] += cum_l
            cum_l = cum_l + length[i].item()
            cum_cl = cum_cl + length_center[i].item()
    else:
        b, m, _ = center_xyz.shape
        index = torch.zeros((b, m, k), dtype=torch.long, device=device)
        dist = torch.zeros((b, m, k), dtype=torch.float32, device=device)
        points_query.knn_query(k, xyz, center_xyz, index, dist)

    return index


def mask_knn(
    k_neighbor,
    xyz,
    center_xyz,
    mask_xyz,
    mask_center_xyz,
    length=None,
    length_center=None,
):
    device = center_xyz.device
    if length is not None and length_center is not None:
        assert (
            len(length) == len(length_center) == len(mask_xyz) == len(mask_center_xyz)
        )
        cum_mask_xyz = [[0] for _ in range(len(mask_xyz))]
        cum_mask_center_xyz = [[0] for _ in range(len(mask_xyz))]
        for i in range(len(mask_xyz)):
            for j in range(len(mask_xyz[i])):
                cum_mask_xyz[i].append(cum_mask_xyz[i][-1] + mask_xyz[i][j])
                cum_mask_center_xyz[i].append(
                    cum_mask_center_xyz[i][-1] + mask_center_xyz[i][j]
                )

        cum_l = 0
        cum_cl = 0
        b, m, _ = center_xyz.shape

        index = torch.zeros((b, m, 3 * k_neighbor + 1), dtype=torch.long, device=device)
        dist = torch.zeros(
            (b, m, 3 * k_neighbor + 1), dtype=torch.float32, device=device
        )
        for i in range(len(length)):
            for j in range(len(cum_mask_xyz[i]) - 1):
                ct_start = cum_mask_xyz[i][j]
                ct_end = cum_mask_xyz[i][j + 1]
                count = 0
                for k in range(len(cum_mask_xyz[i]) - 1):
                    k_tem = k_neighbor
                    xyz_start = cum_mask_center_xyz[i][k]
                    xyz_end = cum_mask_center_xyz[i][k + 1]
                    if j == k:
                        k_tem += 1
                    points_query.knn_query(
                        k_tem,
                        xyz[:, cum_l + xyz_start : cum_l + xyz_end, :],
                        center_xyz[:, cum_cl + ct_start : cum_cl + ct_end, :],
                        index[
                            :,
                            cum_cl + ct_start : cum_cl + ct_end,
                            count : count + k_tem,
                        ],
                        dist[
                            :,
                            cum_cl + ct_start : cum_cl + ct_end,
                            count : count + k_tem,
                        ],
                    )

                    index[
                        :,
                        cum_cl + ct_start : cum_cl + ct_end,
                        count : count + k_tem,
                    ] += (
                        cum_l + xyz_start
                    )
                    if k_tem > k_neighbor:
                        index[
                            :,
                            cum_cl + ct_start : cum_cl + ct_end,
                            count,
                        ] = index[
                            :,
                            cum_cl + ct_start : cum_cl + ct_end,
                            count + k_tem - 1,
                        ]
                    count += k_neighbor
            cum_l = cum_l + length[i].item()
            cum_cl = cum_cl + length_center[i].item()
    else:
        raise NotImplementedError
    return index[:, :, :-1]
