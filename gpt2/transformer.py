import torch.nn as nn
import torch
from models.attention.masked_multi_head_attention import MaskedMultiHeadAttention
from config import GPT2Config


class GPT2Transformer(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.layer_norm_1 = LayerNormalization()
        self.atts = [MaskedMultiHeadAttention() * cfg.num_layer]
        self.dropout_1 = Dropout()
         self.layer_norm_1 = LayerNormalization()
                self.atts = [MaskedMultiHeadAttention() * cfg.num_layer]
                self.dropout_1 = Dropout()
