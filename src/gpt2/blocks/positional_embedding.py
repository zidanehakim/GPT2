import torch
from torch import nn


class LearnedAbsolutePosEmbed(nn.Module):
    def __init__(self, ctx_length: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(ctx_length, embedding_dim)

    def forward(self, idxs_batches: torch.Tensor) -> torch.Tensor:
        return self.embedding(idxs_batches)


class RoPEPosEmbed(nn.Module):
    def __init__(self, ctx_length: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(ctx_length, embedding_dim)

    def forward(self, idxs_batches: torch.Tensor) -> torch.Tensor:
        return self.embedding(idxs_batches)
