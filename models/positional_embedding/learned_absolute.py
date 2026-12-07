import torch
import torch.nn as nn


class LearnedAbsolutePosEmbed(nn.Module):
    def __init__(self, ctx_length: int, embedding_size: int):
        super().__init__()
        self.embedding = nn.Embedding(ctx_length, embedding_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embedding(idx)
