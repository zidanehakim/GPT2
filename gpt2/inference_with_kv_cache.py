from pathlib import Path

import tiktoken
import torch

from gpt2.config import GPT2Config
from gpt2.model import GPT2Model
from util.tokenizer import pad_idxs

DIR = Path(__file__).resolve().parent

cfg = GPT2Config()

BATCH_SIZE = 1
TEMPERATURE = 0.8
TOP_K = 45
MAX_TOKENS = 10000
MAX_RESPONSE_TOKENS = 50

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = (
    torch.bfloat16
    if device.type == "cuda" and torch.cuda.is_bf16_supported()
    else torch.float32
)
print("Inference")
print(f"Device: {device}")
print(f"Dtype: {dtype}\n")


def histories_to_tensor_phase(
    tokenizer: tiktoken.Encoding, histories: list[list[int]]
) -> torch.Tensor:
    padded_idxs_batches = pad_idxs(idxs_batches=histories, pad_idx=tokenizer.eot_token)
    return torch.tensor(padded_idxs_batches, dtype=torch.long, device=device)


def logits_to_next_token_idx_phase(logits_batches: torch.Tensor) -> torch.Tensor:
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
    return torch.multinomial(next_token_probs_batches, num_samples=1)


# Static batching
# Token streaming
if __name__ == "__main__":
    cfg = GPT2Config()
    model = GPT2Model(cfg).to(device, dtype=dtype)
    state_dict = torch.load(
        DIR / "weights" / "best_model.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict=state_dict)
    model.eval()

    tokenizer = tiktoken.get_encoding("gpt2")

    histories: list[list[int]] = [[] for _ in range(BATCH_SIZE)]

    max_tokens_count = 0

    with torch.inference_mode():
        while max_tokens_count < MAX_TOKENS:
            my_prompt = input("Prompt: \n")
            others_prompt = [f"Dummy prompt {i}" for i in range(BATCH_SIZE - 1)]
            prompts = [my_prompt, *others_prompt]

            for history, prompt_idxs in zip(histories, tokenizer.encode_batch(prompts)):
                history.extend(prompt_idxs)

            ctx_windows = histories_to_tensor_phase(
                tokenizer=tokenizer, histories=histories
            )[:, -cfg.ctx_length :]

            start_response_idx = ctx_windows.shape[1]
            end_response_idxs = [-1] * BATCH_SIZE

            # Only allocate what this turn needs (prompt + response), capped at ctx_length
            kv_cache_length = min(
                cfg.ctx_length, ctx_windows.shape[1] + MAX_RESPONSE_TOKENS
            )

            k_cache = torch.zeros(
                (
                    cfg.num_layer,
                    BATCH_SIZE,
                    cfg.num_head,
                    kv_cache_length,
                    cfg.embedding_dim // cfg.num_head,
                ),
                device=device,
                dtype=dtype,
            )
            v_cache = torch.zeros(
                (
                    cfg.num_layer,
                    BATCH_SIZE,
                    cfg.num_head,
                    kv_cache_length,
                    cfg.embedding_dim // cfg.num_head,
                ),
                device=device,
                dtype=dtype,
            )
            pos = 0

            # Prefill phase
            # Generate first kv cache with all context windows
            logits_batches = model(ctx_windows, k_cache, v_cache, pos)
            pos += ctx_windows.shape[1]

            max_response_tokens_count = 0

            print("\nResponse:\n", end="")
            while True:
                next_token_idx_batches = logits_to_next_token_idx_phase(
                    logits_batches=logits_batches
                )
                ended_mask = torch.tensor(
                    [[idx != -1] for idx in end_response_idxs],
                    dtype=torch.bool,
                    device=device,
                )
                masked_next_token_idx_batches = torch.where(
                    ended_mask,
                    torch.full_like(next_token_idx_batches, tokenizer.eot_token),
                    next_token_idx_batches,
                )

                max_tokens_count += 1
                max_response_tokens_count += 1

                ctx_windows = torch.cat(
                    (ctx_windows, masked_next_token_idx_batches), dim=-1
                )
                next_tokens = masked_next_token_idx_batches[:, -1]
                for i, next_token in enumerate(next_tokens):
                    if next_token == tokenizer.eot_token and end_response_idxs[i] == -1:
                        end_response_idxs[i] = len(ctx_windows[i])

                my_index = 0
                if end_response_idxs[my_index] == -1:
                    my_ctx_window = ctx_windows[my_index]
                    my_next_token = tokenizer.decode([my_ctx_window[-1].item()])
                    my_next_token = (
                        my_next_token.lstrip()
                        if start_response_idx == ctx_windows.shape[1] - 1
                        else my_next_token
                    )
                    print(my_next_token, end="", flush=True)

                # We track end response idxs so that we know when the response stop (every token before the first eot)
                # Then we can extend our histories on that range, and pad_idxs function will pad eot token to the left to make token_length equal
                # This way, all padding always goes to the left whether prompt or response, making histories clean
                if (
                    all(idx != -1 for idx in end_response_idxs)
                    or max_tokens_count >= MAX_TOKENS
                    or max_response_tokens_count >= MAX_RESPONSE_TOKENS
                    # KV cache is full, next decode would write past ctx_length
                    or pos >= kv_cache_length
                ):
                    for i, history in enumerate(histories):
                        end_response_idx = (
                            end_response_idxs[i] if end_response_idxs[i] != -1 else None
                        )
                        history.extend(
                            ctx_windows[i, start_response_idx:end_response_idx].tolist()
                        )

                    print("\n\n")
                    break

                # Decode phase
                # Generate next token with kv_cache only with last token
                logits_batches = model(
                    masked_next_token_idx_batches, k_cache, v_cache, pos
                )
                pos += 1

    print("\nOut of token, session ended.")
