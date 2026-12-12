import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()

        expansion_dim = 4 * embedding_dim
        projection_dim = embedding_dim

        linear_1 = nn.Linear(projection_dim, expansion_dim)
        linear_2 = nn.Linear(expansion_dim, projection_dim)
        self.ff = nn.Sequential(linear_1, nn.ReLU(), linear_2)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.ff(tensor)
