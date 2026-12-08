from dataclasses import dataclass


@dataclass
class GPT2Config:
    vocab_size: int = 50257
    ctx_length: int = 1024
    embedding_dim: int = 768
    num_head: int = 12
    num_layer: int = 12
    dropout_prob: float = 0.1
