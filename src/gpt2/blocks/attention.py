import torch
from torch import nn
from gpt2.blocks.positional_embedding import RoPEPosEmbed, ALiBiPosEmbed


class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, num_head: int, embedding_dim: int, dropout_prob: int):
        super().__init__()

        self.k_embedding_dim = embedding_dim
        self.num_head = num_head
        self.head_dim = embedding_dim // num_head

        self.dropout = nn.Dropout(dropout_prob)

        self.wq = nn.Linear(embedding_dim, embedding_dim)
        self.wk = nn.Linear(embedding_dim, self.k_embedding_dim)
        self.wv = nn.Linear(embedding_dim, embedding_dim)

        self.w0 = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        # (batch_size, token_length, embedding_dim)
        q = self.wq(tensor)
        k = self.wk(tensor)
        v = self.wv(tensor)

        # (batch_size, token_length, num_head, head_dim)
        q = q.reshape(q.shape[0], q.shape[1], self.num_head, self.head_dim)
        k = k.reshape(k.shape[0], k.shape[1], self.num_head, self.head_dim)
        v = v.reshape(v.shape[0], v.shape[1], self.num_head, self.head_dim)

        # (batch_size, num_head, token_length, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # (batch_size, num_head, token_length, head_dim)
        cv = (
            self.dropout(
                torch.softmax(
                    (q @ k.transpose(-2, -1)) / self.k_embedding_dim**0.5, dim=-1
                )
            )
            @ v
        )

        # (batch_size, token_length, num_head, head_dim)
        cv = cv.transpose(2, 1)

        # (batch_size, token_length, embedding_dim)
        cv = cv.reshape(cv.shape[0], cv.shape[1], self.num_head * self.head_dim)

        return self.w0(cv)


class MaskedMultiHeadAttentionWithRoPE(nn.Module):
    def __init__(
        self, num_head: int, embedding_dim: int, dropout_prob: int, ctx_length: int
    ):
        super().__init__()

        self.k_embedding_dim = embedding_dim
        self.num_head = num_head
        self.head_dim = embedding_dim // num_head

        self.dropout = nn.Dropout(dropout_prob)

        self.wq = nn.Linear(embedding_dim, embedding_dim)
        self.wk = nn.Linear(embedding_dim, self.k_embedding_dim)
        self.wv = nn.Linear(embedding_dim, embedding_dim)

        self.w0 = nn.Linear(embedding_dim, embedding_dim)

        self.rope = RoPEPosEmbed(ctx_length, self.head_dim)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        # (batch_size, token_length, embedding_dim)
        q = self.wq(tensor)
        k = self.wk(tensor)
        v = self.wv(tensor)

        # (batch_size, token_length, num_head, head_dim)
        q = q.reshape(q.shape[0], q.shape[1], self.num_head, self.head_dim)
        k = k.reshape(k.shape[0], k.shape[1], self.num_head, self.head_dim)
        v = v.reshape(v.shape[0], v.shape[1], self.num_head, self.head_dim)

        # # Rotated query and key
        # q = self.rope(q)
        # k = self.rope(k)

        # (batch_size, num_head, token_length, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # (batch_size, num_head, token_length, token_length)
        att_score = q @ k.transpose(-2, -1)
        scaled_att_score = att_score / self.k_embedding_dim**0.5
        scaled_att_weight = torch.softmax(scaled_att_score, dim=-1)
        scaled_att_weight = self.dropout(scaled_att_weight)

        # (batch_size, num_head, token_length, head_dim)
        cv = scaled_att_weight @ v

        # (batch_size, token_length, num_head, head_dim)
        cv = cv.transpose(2, 1)

        # (batch_size, token_length, embedding_dim)
        cv = cv.reshape(cv.shape[0], cv.shape[1], self.num_head * self.head_dim)

        return self.w0(cv)


class MaskedMultiHeadAttentionWithALiBi(nn.Module):
    def __init__(
        self, num_head: int, embedding_dim: int, dropout_prob: int, ctx_length: int
    ):
        super().__init__()

        self.k_embedding_dim = embedding_dim
        self.num_head = num_head
        self.head_dim = embedding_dim // num_head

        self.dropout = nn.Dropout(dropout_prob)

        self.wq = nn.Linear(embedding_dim, embedding_dim)
        self.wk = nn.Linear(embedding_dim, self.k_embedding_dim)
        self.wv = nn.Linear(embedding_dim, embedding_dim)

        self.w0 = nn.Linear(embedding_dim, embedding_dim)

        self.alibi = ALiBiPosEmbed(ctx_length, num_head)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        # (batch_size, token_length, embedding_dim)
        q = self.wq(tensor)
        k = self.wk(tensor)
        v = self.wv(tensor)

        # (batch_size, token_length, num_head, head_dim)
        q = q.reshape(q.shape[0], q.shape[1], self.num_head, self.head_dim)
        k = k.reshape(k.shape[0], k.shape[1], self.num_head, self.head_dim)
        v = v.reshape(v.shape[0], v.shape[1], self.num_head, self.head_dim)

        # (batch_size, num_head, token_length, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # (batch_size, num_head, token_length, token_length)
        att_score = q @ k.transpose(-2, -1)
        scaled_att_score = att_score / self.k_embedding_dim**0.5

        # ALiBi
        scaled_att_score = self.alibi(scaled_att_score)

        scaled_att_weight = torch.softmax(scaled_att_score, dim=-1)
        scaled_att_weight = self.dropout(scaled_att_weight)

        # (batch_size, num_head, token_length, head_dim)
        cv = scaled_att_weight @ v

        # (batch_size, token_length, num_head, head_dim)
        cv = cv.transpose(2, 1)

        # (batch_size, token_length, embedding_dim)
        cv = cv.reshape(cv.shape[0], cv.shape[1], self.num_head * self.head_dim)

        return self.w0(cv)
