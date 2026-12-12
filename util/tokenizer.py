import torch


def pad_idxs(idxs_batches: list[list[int]], pad_idx: int) -> torch.Tensor:
    max_length = max(len(idxs) for idxs in idxs_batches)
    padded_idxs_batches = [
        [pad_idx] * (max_length - len(idxs)) + idxs for idxs in idxs_batches
    ]

    return padded_idxs_batches
