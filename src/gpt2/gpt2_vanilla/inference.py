import tiktoken
import torch
from gpt2.gpt2_vanilla.config import GPT2Config
from gpt2.util.tokenizer import pad_idxs
from gpt2.gpt2_vanilla.model import GPT2Model

PROMPT_SIZE = 2
TEMPERATURE = 0.8
TOP_K = 45


def ctx_window_to_tensor_phase(
    tokenizer: tiktoken.Encoding, ctx_windows: list[list[str]]
) -> torch.Tensor:
    idxs_batches = tokenizer.encode_batch(ctx_windows)
    padded_idxs_batches = pad_idxs(
        idxs_batches, tokenizer.eot_token, GPT2Config.ctx_length
    )
    print(f"Tokenized prompts: {padded_idxs_batches}")

    tensor_idxs_batches = torch.tensor(padded_idxs_batches)
    print(f"Tensor prompts shape: {tensor_idxs_batches.shape}")

    return tensor_idxs_batches


def tensor_to_logits_phase(
    model: GPT2Model, tensor_idxs_batches: torch.Tensor
) -> torch.Tensor:
    logits_batches = model(tensor_idxs_batches)
    print(f"Logits shape: {logits_batches.shape}")

    return logits_batches


def logits_to_next_token_idx_phase(
    tokenizer: tiktoken.Encoding, logits_batches: torch.Tensor
):
    next_token_logits_batches = logits_batches[:, -1, :]

    # Temperature scaling
    scaled_next_token_logits_batches = next_token_logits_batches / TEMPERATURE

    # Top K
    v, _ = torch.topk(scaled_next_token_logits_batches, TOP_K)
    threshold = v[:, -1:]
    masked_scaled_next_token_logits_batches = (
        scaled_next_token_logits_batches.masked_fill(
            scaled_next_token_logits_batches < threshold, float("-inf")
        )
    )

    next_token_probs_batches = torch.softmax(
        masked_scaled_next_token_logits_batches, dim=-1
    )
    next_token_idx_batches = torch.argmax(
        next_token_probs_batches, dim=-1, keepdim=True
    )
    print(f"Next token indexes: {next_token_idx_batches}")

    return next_token_idx_batches


if __name__ == "__main__":
    ctx_windows = [[] * PROMPT_SIZE]

    while True:
        prompt = input("Prompt: ")

        my_ctx_window = ctx_windows[-1]
        my_ctx_window += prompt
        my_ctx_window = my_ctx_window[-GPT2Config.ctx_length:]

        response_start_idx = len(my_ctx_window)

        while True:
            tokenizer = tiktoken.get_encoding("gpt2")
            model = GPT2Model(GPT2Config)

            tensor_idxs_batches = ctx_window_to_tensor_phase(
                tokenizer=tokenizer, ctx_window_batches=ctx_windows
            )
            logits_batches = tensor_to_logits_phase(
                model=model, tensor_idxs_batches=tensor_idxs_batches
            )
            next_token_idx_batches = logits_to_next_token_idx_phase(
                tokenizer=tokenizer, logits_batches=logits_batches
            )

            ctx_windows = [idxs[-ctx_length:] for next_token in next_token_batches]

            my_next_token = next_token_batches[-1]
            my_ctx_window += 


            if my_next_token == tokenizer.eot_token:
                print(f"Response: {}")
