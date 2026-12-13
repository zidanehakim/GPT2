import torch
from torch import nn


class LearnedAbsolutePosEmbed(nn.Module):
    def __init__(self, ctx_length: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(ctx_length, embedding_dim)

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        return self.embedding(pos)


class RoPEPosEmbed(nn.Module):
    def __init__(self, ctx_length: int, head_dim: int):
        super().__init__()
        self.base = 10000
        self.head_dim = head_dim

        i = torch.arange(head_dim // 2)
        pos = torch.arange(ctx_length)
        theta = self.base ** (-2 * i / head_dim)
        angle = torch.outer(pos, theta)

        self.register_buffer("sin", angle.sin(), persistent=False)
        self.register_buffer("cos", angle.cos(), persistent=False)

    def forward(self, tensor: torch.Tensor, pos: int = 0) -> torch.Tensor:
        # (batch_size, token_length, num_head, head_dim)
        tensor_even = tensor[:, :, :, 0::2]
        tensor_odd = tensor[:, :, :, 1::2]

        token_length = tensor.shape[1]

        # Start rotating from pos, on Decode phase the new token is at pos, not 0
        sin = self.sin[pos : pos + token_length].unsqueeze(1)
        cos = self.cos[pos : pos + token_length].unsqueeze(1)

        rotated_tensor_even = tensor_even * cos - tensor_odd * sin
        rotated_tensor_odd = tensor_even * sin + tensor_odd * cos

        return torch.stack((rotated_tensor_even, rotated_tensor_odd), dim=-1).flatten(
            -2
        )


class ALiBiPosEmbed(nn.Module):
    def __init__(self, ctx_length: int, num_head: int):
        super().__init__()
        # From original ALibi paper, in vizuara heads are assumed 8, thus ratio = 0.5
        ratio = 2 ** (-8 / num_head)
        # (num_head), head starts from 1
        slope = ratio ** torch.arange(1, num_head + 1)
        pos = torch.arange(ctx_length)

        # Broadcasting or Outer Subtraction for (i-j)
        # (ctx_length, ctx_length)
        distance = pos[:, None] - pos[None, :]

        # Broadcasting or Outer Multiplication for slope * distance, cant use outer() since it only accepts 1D
        # (num_head, ctx_length, ctx_length)
        penalty = slope[:, None, None] * distance[None, :, :]

        self.register_buffer("penalty", penalty, persistent=False)

    def forward(self, tensor: torch.Tensor, pos: int = 0) -> torch.Tensor:
        q_token_length = tensor.shape[-2]
        k_token_length = tensor.shape[-1]
        # Query rows start from pos, on Decode phase the new token is at pos, not 0
        # Key columns always start from 0 since kv cache holds every previous token
        penalty = self.penalty[:, pos : pos + q_token_length, :k_token_length]

        # (batch_size, num_head, q_token_length, k_token_length)
        # (num_head, q_token_length, k_token_length)
        return tensor - penalty


class SinusoidalPosEmbed(nn.Module):
    def __init__(self, ctx_length: int, embedding_dim: int):
        super().__init__()

        self.base = 10000

        pos = torch.arange(ctx_length)
        i = torch.arange(embedding_dim // 2)
        theta = self.base ** (-2 * i / embedding_dim)
        angle = torch.outer(pos, theta)

        sin = angle.sin()
        cos = angle.cos()

        # (ctx_length, embedding_dim)
        pe = torch.stack((sin, cos), dim=-1).flatten(-2)

        self.register_buffer("pe", pe, persistent=False)

    def forward(self, token_length: int, pos: int = 0) -> torch.Tensor:
        # (token_length, embedding_dim)
        # Start from pos, on Decode phase the new token is at pos, not 0
        return self.pe[pos : pos + token_length]
