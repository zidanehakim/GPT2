import torch
from torch import nn

from blocks.dropout import Dropout
from blocks.layer_normalization import LayerNormalization
from blocks.token_embedding import LearnedAbsoluteTokenEmbed
from gpt2.config import GPT2Config
from gpt2.transformer import GPT2Transformer


class GPT2Model(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()

        self.token_embed = LearnedAbsoluteTokenEmbed(cfg.vocab_size, cfg.embedding_dim)
        # self.pos_embed = LearnedAbsolutePosEmbed(cfg.ctx_length, cfg.embedding_dim)
        # self.pos_embed = SinusoidalPosEmbed(cfg.ctx_length, cfg.embedding_dim)
        self.dropout = Dropout(cfg.dropout_prob)

        self.trfs = nn.ModuleList([GPT2Transformer(cfg) for _ in range(cfg.num_layer)])

        self.final_layer_norm = LayerNormalization()
        self.out_head = nn.Linear(cfg.embedding_dim, cfg.vocab_size)

        self.register_buffer("pos", torch.arange(cfg.ctx_length), persistent=False)

    def forward(
        self,
        tensor: torch.Tensor,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        pos: int = 0,
    ) -> torch.Tensor:
        x = self.token_embed(tensor)
        # x += self.pos_embed(self.pos[pos : pos + x.shape[1]])
        # x += self.pos_embed(x.shape[1], pos)
        x = self.dropout(x)

        for i, trf in enumerate(self.trfs):
            k_cache_i = k_cache[i] if k_cache is not None else None
            v_cache_i = v_cache[i] if v_cache is not None else None
            # kv cache at head i will update itself in place due to passing object reference
            x = trf(x, k_cache_i, v_cache_i, pos)

        x = self.final_layer_norm(x)
        x = self.out_head(x)

        return x
