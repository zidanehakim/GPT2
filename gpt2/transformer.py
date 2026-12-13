import torch
from torch import nn

from blocks.attention import (
    MaskedMultiHeadAttentionWithRoPE,
)
from blocks.dropout import Dropout
from blocks.feed_forward import FeedForward
from blocks.layer_normalization import LayerNormalization
from gpt2.config import GPT2Config


class GPT2Transformer(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()

        self.layer_norm_1 = LayerNormalization()
        # self.atts = MaskedMultiHeadAttention(
        #     cfg.num_head, cfg.embedding_dim, cfg.dropout_prob
        # )
        # self.atts = MaskedMultiHeadAttentionWithALiBi(
        #     cfg.num_head, cfg.embedding_dim, cfg.dropout_prob, cfg.ctx_length
        # )
        self.atts = MaskedMultiHeadAttentionWithRoPE(
            cfg.num_head, cfg.embedding_dim, cfg.dropout_prob, cfg.ctx_length
        )
        self.dropout_1 = Dropout(cfg.dropout_prob)

        self.layer_norm_2 = LayerNormalization()
        self.feed_forward = FeedForward(cfg.embedding_dim)
        self.dropout_2 = Dropout(cfg.dropout_prob)

    def forward(
        self,
        tensor: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        pos: int = 0,
    ) -> torch.Tensor:
        x = tensor
        y = self.layer_norm_1(x)
        y = self.atts(y, k_cache, v_cache, pos)
        y = self.dropout_1(y) + x

        x = y
        y = self.layer_norm_2(x)
        y = self.feed_forward(y)
        y = self.dropout_2(y) + x

        return y
