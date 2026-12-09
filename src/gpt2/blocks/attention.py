import torch
from torch import nn


class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, num_head: int, embedding_dim: int):
        super().__init__()

        self.k_embedding_dim = embedding_dim
        self.head_dim = embedding_dim // num_head

        self.wq = nn.Linear(embedding_dim, embedding_dim)
        self.wk = nn.Linear(embedding_dim, self.k_embedding_dim)
        self.wv = nn.Linear(embedding_dim, embedding_dim)

        self.w0 = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        q = self.wq(tensor)
        k = self.wk(tensor)
        v = self.wv(tensor)

        qs = q.view()
        ks = k.view()
        vs = v.view()

        cvs = nn.Softmax((qs @ ks.transpose) / self.k_embedding_dim**0.5) @ vs
        cv = cvs.view()

        return self.w0(cv)
