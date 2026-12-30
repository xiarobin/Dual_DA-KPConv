import torch


def gather(
    features: torch.Tensor, indices: torch.Tensor, transpose=False
) -> torch.Tensor:
    if len(features.shape) == 2:
        N, C = features.shape
        M, K = indices.shape
        extended_idx = indices.unsqueeze(-1).expand(M, K, C)
        extended_feats = features.unsqueeze(-2).expand(N, K, C)
        neighbors_feats = torch.gather(extended_feats, 0, extended_idx)
        neighbors_feats = neighbors_feats.permute(0, 2, 1).contiguous()

    elif len(features.shape) == 3:
        if transpose:
            features = features.permute(0, 2, 1).contiguous()
        B, N, C = features.shape
        B, M, K = indices.shape
        extended_idx = indices.unsqueeze(-1).expand(B, M, K, C)
        extended_feats = features.unsqueeze(-2).expand(B, N, K, C)
        neighbors_feats = torch.gather(extended_feats, 1, extended_idx)
        neighbors_feats = neighbors_feats.permute(0, 3, 1, 2).contiguous()
    else:
        raise NotImplementedError

    del features, extended_feats, extended_idx
    return neighbors_feats
