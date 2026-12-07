import torch
import torch.nn as nn


class LearnedAbsoluteTokenEmbed(nn.Module):
    def __init__(self, vocab_size: int, embedding_size: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embedding(idx)
