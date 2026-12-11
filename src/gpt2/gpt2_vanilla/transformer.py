import torch
from gpt2.blocks.attention import (
    MaskedMultiHeadAttention,
    MaskedMultiHeadAttentionWithRoPE,
    MaskedMultiHeadAttentionWithALiBi,
)
from gpt2.blocks.dropout import Dropout
from gpt2.blocks.feed_forward import FeedForward
from gpt2.blocks.layer_normalization import LayerNormalization
from gpt2.gpt2_vanilla.config import GPT2Config
from torch import nn


class GPT2Transformer(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()

        self.layer_norm_1 = LayerNormalization()
        # self.atts = MaskedMultiHeadAttention(
        #     cfg.num_head, cfg.embedding_dim, cfg.dropout_prob
        # )
        # self.atts = MaskedMultiHeadAttentionWithRoPE(
        #     cfg.num_head, cfg.embedding_dim, cfg.dropout_prob, cfg.ctx_length
        # )
        self.atts = MaskedMultiHeadAttentionWithALiBi(
            cfg.num_head, cfg.embedding_dim, cfg.dropout_prob, cfg.ctx_length
        )
        self.dropout_1 = Dropout(cfg.dropout_prob)

        self.layer_norm_2 = LayerNormalization()
        self.feed_forward = FeedForward(cfg.embedding_dim)
        self.dropout_2 = Dropout(cfg.dropout_prob)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        x = tensor
        y = self.layer_norm_1(x)
        y = self.atts(y)
        y = self.dropout_1(y) + x

        x = y
        y = self.layer_norm_2(x)
        y = self.feed_forward(y)
        y = self.dropout_2(y) + x

        return y
