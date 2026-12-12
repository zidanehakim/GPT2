import torch
from gpt2.blocks.dropout import Dropout
from gpt2.blocks.layer_normalization import LayerNormalization
from gpt2.blocks.positional_embedding import LearnedAbsolutePosEmbed, SinusoidalPosEmbed
from gpt2.blocks.token_embedding import LearnedAbsoluteTokenEmbed
from gpt2.gpt2_vanilla.config import GPT2Config
from gpt2.gpt2_vanilla.transformer import GPT2Transformer
from torch import nn


class GPT2Model(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()

        self.token_embed = LearnedAbsoluteTokenEmbed(cfg.vocab_size, cfg.embedding_dim)
        self.pos_embed = LearnedAbsolutePosEmbed(cfg.ctx_length, cfg.embedding_dim)
        self.dropout = Dropout(cfg.dropout_prob)

        self.trfs = nn.Sequential(*[GPT2Transformer(cfg) for _ in range(cfg.num_layer)])

        self.final_layer_norm = LayerNormalization()
        self.out_head = nn.Linear(cfg.embedding_dim, cfg.vocab_size)

        self.register_buffer("pos", torch.arange(cfg.ctx_length), persistent=False)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        x = self.token_embed(tensor)
        x += self.pos_embed(self.pos[: x.shape[1]])
        x = self.dropout(x)

        x = self.trfs(x)

        x = self.final_layer_norm(x)
        x = self.out_head(x)

        return x


class GPT2ModelWithSinusoidal(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()

        self.token_embed = LearnedAbsoluteTokenEmbed(cfg.vocab_size, cfg.embedding_dim)
        self.pos_embed = SinusoidalPosEmbed(cfg.ctx_length, cfg.embedding_dim)
        self.dropout = Dropout(cfg.dropout_prob)

        self.trfs = nn.Sequential(*[GPT2Transformer(cfg) for _ in range(cfg.num_layer)])

        self.final_layer_norm = LayerNormalization()
        self.out_head = nn.Linear(cfg.embedding_dim, cfg.vocab_size)

        self.register_buffer("pos", torch.arange(cfg.ctx_length), persistent=False)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        x = self.token_embed(tensor)
        x += self.pos_embed(x.shape[1])
        x = self.dropout(x)

        x = self.trfs(x)

        x = self.final_layer_norm(x)
        x = self.out_head(x)

        return x
