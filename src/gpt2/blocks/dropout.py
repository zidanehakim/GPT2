import torch
from torch import nn


class Dropout(nn.Module):
    def __init__(self, dropout_prob: float):
        super().__init__()

        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.dropout(tensor)
