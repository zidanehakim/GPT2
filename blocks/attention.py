import torch
from torch import nn

from blocks.positional_embedding import ALiBiPosEmbed, RoPEPosEmbed


class MaskedMultiHeadAttention(nn.Module):
    def __init__(self, num_head: int, embedding_dim: int, dropout_prob: int):
        super().__init__()

        self.num_head = num_head
        self.head_dim = embedding_dim // num_head

        self.dropout = nn.Dropout(dropout_prob)

        self.wq = nn.Linear(embedding_dim, embedding_dim)
        self.wk = nn.Linear(embedding_dim, embedding_dim)
        self.wv = nn.Linear(embedding_dim, embedding_dim)

        self.w0 = nn.Linear(embedding_dim, embedding_dim)

    def forward(
        self,
        tensor: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        pos: int = 0,
    ) -> torch.Tensor:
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

        # Append KV cache to the KV and update k_cache
        if k_cache is not None and v_cache is not None:
            token_length = k.shape[2]
            # Token length would be all tokens prompt in Prefill phase, e.g 5
            # However on Decode phase, it is always 1
            end = pos + token_length

            # Change some part of the current kv cache left to right
            k_cache[..., pos:end, :] = k
            v_cache[..., pos:end, :] = v

            # Get all kv cache from left to right until current position
            k = k_cache[..., :end, :]
            v = v_cache[..., :end, :]

        # (batch_size, num_head, q_token_length, k_token_length)
        att_score = q @ k.transpose(-2, -1)
        scaled_att_score = att_score / self.head_dim**0.5
        # (q_token_length, k_token_length)
        # Query i sits at position pos + i, so it can see keys up to pos + i
        # On Decode phase, q_token_length is 1 and nothing gets masked
        causal_mask = torch.triu(
            torch.ones(
                q.shape[2], k.shape[2], dtype=torch.bool, device=scaled_att_score.device
            ),
            diagonal=pos + 1,
        )
        masked_scaled_att_score = scaled_att_score.masked_fill(
            causal_mask, float("-inf")
        )
        masked_scaled_att_weight = torch.softmax(masked_scaled_att_score, dim=-1)
        masked_scaled_att_weight = self.dropout(masked_scaled_att_weight)

        # (batch_size, num_head, token_length, head_dim)
        cv = masked_scaled_att_weight @ v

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

        self.num_head = num_head
        self.head_dim = embedding_dim // num_head

        self.dropout = nn.Dropout(dropout_prob)

        self.wq = nn.Linear(embedding_dim, embedding_dim)
        self.wk = nn.Linear(embedding_dim, embedding_dim)
        self.wv = nn.Linear(embedding_dim, embedding_dim)

        self.w0 = nn.Linear(embedding_dim, embedding_dim)

        self.rope = RoPEPosEmbed(ctx_length, self.head_dim)

    def forward(
        self,
        tensor: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        pos: int = 0,
    ) -> torch.Tensor:
        # (batch_size, token_length, embedding_dim)
        q = self.wq(tensor)
        k = self.wk(tensor)
        v = self.wv(tensor)

        # (batch_size, token_length, num_head, head_dim)
        q = q.reshape(q.shape[0], q.shape[1], self.num_head, self.head_dim)
        k = k.reshape(k.shape[0], k.shape[1], self.num_head, self.head_dim)
        v = v.reshape(v.shape[0], v.shape[1], self.num_head, self.head_dim)

        # # Rotated query and key
        q = self.rope(q, pos)
        k = self.rope(k, pos)

        # (batch_size, num_head, token_length, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Append KV cache to the KV and update k_cache
        if k_cache is not None and v_cache is not None:
            token_length = k.shape[2]
            # Token length would be all tokens prompt in Prefill phase, e.g 5
            # However on Decode phase, it is always 1
            end = pos + token_length

            # Change some part of the current kv cache left to right
            k_cache[..., pos:end, :] = k
            v_cache[..., pos:end, :] = v

            # Get all kv cache from left to right until current position
            k = k_cache[..., :end, :]
            v = v_cache[..., :end, :]

        # (batch_size, num_head, q_token_length, k_token_length)
        att_score = q @ k.transpose(-2, -1)
        scaled_att_score = att_score / self.head_dim**0.5
        # (q_token_length, k_token_length)
        # Query i sits at position pos + i, so it can see keys up to pos + i
        # On Decode phase, q_token_length is 1 and nothing gets masked
        causal_mask = torch.triu(
            torch.ones(
                q.shape[2], k.shape[2], dtype=torch.bool, device=scaled_att_score.device
            ),
            diagonal=pos + 1,
        )
        masked_scaled_att_score = scaled_att_score.masked_fill(
            causal_mask, float("-inf")
        )
        masked_scaled_att_weight = torch.softmax(masked_scaled_att_score, dim=-1)
        masked_scaled_att_weight = self.dropout(masked_scaled_att_weight)

        # (batch_size, num_head, token_length, head_dim)
        cv = masked_scaled_att_weight @ v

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

        self.num_head = num_head
        self.head_dim = embedding_dim // num_head

        self.dropout = nn.Dropout(dropout_prob)

        self.wq = nn.Linear(embedding_dim, embedding_dim)
        self.wk = nn.Linear(embedding_dim, embedding_dim)
        self.wv = nn.Linear(embedding_dim, embedding_dim)

        self.w0 = nn.Linear(embedding_dim, embedding_dim)

        self.alibi = ALiBiPosEmbed(ctx_length, num_head)

    def forward(
        self,
        tensor: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        pos: int = 0,
    ) -> torch.Tensor:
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

        # Append KV cache to the KV and update k_cache
        if k_cache is not None and v_cache is not None:
            token_length = k.shape[2]
            # Token length would be all tokens prompt in Prefill phase, e.g 5
            # However on Decode phase, it is always 1
            end = pos + token_length

            # Change some part of the current kv cache left to right
            k_cache[..., pos:end, :] = k
            v_cache[..., pos:end, :] = v

            # Get all kv cache from left to right until current position
            k = k_cache[..., :end, :]
            v = v_cache[..., :end, :]

        # (batch_size, num_head, q_token_length, k_token_length)
        att_score = q @ k.transpose(-2, -1)
        scaled_att_score = att_score / self.head_dim**0.5
        # (q_token_length, k_token_length)
        # Query i sits at position pos + i, so it can see keys up to pos + i
        # On Decode phase, q_token_length is 1 and nothing gets masked
        causal_mask = torch.triu(
            torch.ones(
                q.shape[2], k.shape[2], dtype=torch.bool, device=scaled_att_score.device
            ),
            diagonal=pos + 1,
        )
        masked_scaled_att_score = scaled_att_score.masked_fill(
            causal_mask, float("-inf")
        )

        # ALiBi
        masked_scaled_att_score = self.alibi(masked_scaled_att_score, pos)

        masked_scaled_att_weight = torch.softmax(masked_scaled_att_score, dim=-1)
        masked_scaled_att_weight = self.dropout(masked_scaled_att_weight)

        # (batch_size, num_head, token_length, head_dim)
        cv = masked_scaled_att_weight @ v

        # (batch_size, token_length, num_head, head_dim)
        cv = cv.transpose(2, 1)

        # (batch_size, token_length, embedding_dim)
        cv = cv.reshape(cv.shape[0], cv.shape[1], self.num_head * self.head_dim)

        return self.w0(cv)
