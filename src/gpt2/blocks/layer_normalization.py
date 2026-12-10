import torch
from torch import nn


class LayerNormalization(nn.Module):
    def __init__(self):
        super().__init__()
        self.eps = 1e-5

    def forward(self, tensor: torch.Tensor):
        mean = tensor.mean(-1, keepdim=True)
        std = tensor.std(-1, keepdim=True)

        return (tensor - mean) / (std + self.eps)
