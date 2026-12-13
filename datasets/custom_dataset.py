from pathlib import Path

import tiktoken
import torch
from torch.utils.data import Dataset

DIR = Path(__file__).resolve().parent
FOLDERS_PATHS = [DIR / "harry_potter", DIR / "sherlock_holmes"]


def load_corpus_tokens(
    tokenizer: tiktoken.Encoding,
) -> list[int]:
    tokens: list[int] = []
    for fp in FOLDERS_PATHS:
        print(fp)
        path = Path(fp)
        for book in sorted(path.glob("*.txt")):
            content = book.read_text(encoding="utf-8")
            tokens.extend(tokenizer.encode_ordinary(content))
            tokens.append(tokenizer.eot_token)

    return tokens


class CustomDataset(Dataset):
    def __init__(
        self,
        device,
        tokens: torch.Tensor,
        ctx_length: int,
        stride: int,
    ):

        self.x = []
        self.y = []

        last_i = len(tokens) - ctx_length - 1
        for i in range(0, last_i + 1, stride):
            self.x.append(tokens[i : i + ctx_length])
            self.y.append(tokens[i + 1 : i + 1 + ctx_length])

        self.x = torch.tensor(self.x, device=device, dtype=torch.long)
        self.y = torch.tensor(self.y, device=device, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.x)  # or self.y

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]
