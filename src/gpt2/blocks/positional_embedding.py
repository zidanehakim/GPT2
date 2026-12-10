import torch
from torch import nn


class LearnedAbsolutePosEmbed(nn.Module):
    def __init__(self, ctx_length: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(ctx_length, embedding_dim)

    def forward(self, idxs_batches: torch.Tensor) -> torch.Tensor:
        return self.embedding(idxs_batches)


class RoPEPosEmbed(nn.Module):
    def __init__(self, ctx_length: int, head_dim: int):
        super().__init__()
        self.base = 10000
        self.head_dim = head_dim

        i = torch.arange(head_dim // 2)
        pos = torch.arange(ctx_length)
        theta = self.base ** (-2 * i / head_dim)
        angle = torch.outer(pos, theta)

        self.register_buffer("cos", angle.cos(), persistent=False)
        self.register_buffer("sin", angle.sin(), persistent=False)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        # (batch_size, token_length, num_head, head_dim)
        tensor_even = tensor[:, :, :, 0::2]
        tensor_odd = tensor[:, :, :, 1::2]

        token_length = tensor.shape[1]

        cos = self.cos[:token_length].unsqueeze(1)
        sin = self.sin[:token_length].unsqueeze(1)

        rotated_tensor_even = tensor_even * cos - tensor_odd * sin
        rotated_tensor_odd = tensor_even * sin + tensor_odd * cos

        return torch.stack((rotated_tensor_even, rotated_tensor_odd), dim=-1).flatten(
            -2
        )


class ALiBiPosEmbed(nn.Module):
    def __init__(self, ctx_length: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(ctx_length, embedding_dim)

    def forward(self, idxs_batches: torch.Tensor) -> torch.Tensor:
        return self.embedding(idxs_batches)
