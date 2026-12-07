import tiktoken


class Tokenizer:
    def __init__(self, model_name: str):
        self.encoding = tiktoken.get_encoding(model_name)

    def encode(self, words: list[str]) -> list[int]:
        return self.encoding.encode(words)

    def decode(self, idxs: list[int]) -> list[str]:
        return self.encoding.decode(idxs)
