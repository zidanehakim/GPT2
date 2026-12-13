# GPT-2 From Scratch

A from-scratch PyTorch implementation of a GPT-2 style decoder-only transformer, built for learning.
Every block (attention, layer norm, feed forward, positional embeddings) is hand-written, trained on
Harry Potter + Sherlock Holmes books, and served with batched, streaming inference with and without a
KV cache.

This README doubles as my notes: **what** each piece does, **where** it lives, and **why** it is
written the way it is.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Setup](#setup)
- [Usage](#usage)
- [Architecture](#architecture)
- [Positional Embeddings](#positional-embeddings)
- [Masked Multi-Head Attention](#masked-multi-head-attention)
- [Training](#training)
- [Inference](#inference)
- [KV Cache](#kv-cache)
- [Differences From the Original GPT-2](#differences-from-the-original-gpt-2)
- [Lessons Learned](#lessons-learned)

---

## Project Structure

```
GPT2/
├── blocks/                         # Reusable building blocks
│   ├── attention.py                # Masked MHA: plain, RoPE, ALiBi (all support KV cache)
│   ├── positional_embedding.py     # Learned absolute, Sinusoidal, RoPE, ALiBi
│   ├── token_embedding.py          # Learned token embedding (nn.Embedding)
│   ├── feed_forward.py             # Linear -> ReLU -> Linear (4x expansion)
│   ├── layer_normalization.py      # LayerNorm from scratch
│   └── dropout.py                  # Thin wrapper over nn.Dropout
├── gpt2/
│   ├── config.py                   # GPT2Config hyperparameters
│   ├── transformer.py              # One transformer block (pre-norm + residuals)
│   ├── model.py                    # Full GPT2Model (embed -> N blocks -> LM head)
│   ├── train.py                    # Training loop, eval, early stopping, loss plot
│   ├── inference.py                # Batched streaming inference, no KV cache
│   ├── inference_with_kv_cache.py  # Batched streaming inference, with KV cache
│   ├── inference_real_weight.py    # Same loop using Hugging Face's pretrained GPT-2
│   ├── weights/best_model.pt       # Saved checkpoint (gitignored)
│   └── plots/train_val_loss.png    # Loss curve (gitignored)
├── datasets/
│   ├── custom_dataset.py           # Corpus loading + sliding-window Dataset
│   ├── harry_potter/               # Book1.txt ... Book7.txt
│   └── sherlock_holmes/            # 4 novels
└── util/
    └── tokenizer.py                # pad_idxs: left-pads token lists to equal length
```

---

## Setup

Uses [uv](https://docs.astral.sh/uv/) and Python `3.15.2`. PyTorch is pulled from the CUDA 13.2 index
(see `pyproject.toml`).

```bash
uv sync
```

Packages (`blocks`, `datasets`, `gpt2`, `util`) are imported top-level, e.g. `from blocks.attention import ...`,
so run scripts as modules from the repo root.

---

## Usage

```bash
# Train (resumes from gpt2/weights/best_model.pt if it exists)
uv run python -m gpt2.train

# Chat with my trained model, no KV cache
uv run python -m gpt2.inference

# Chat with my trained model, with KV cache
uv run python -m gpt2.inference_with_kv_cache

# Same chat loop, but with Hugging Face's pretrained GPT-2 weights (sanity check)
uv run python -m gpt2.inference_real_weight
```

All scripts auto-pick `cuda` if available and use `bfloat16` when the GPU supports it, else `float32`.

### Inference knobs (top of each inference file)

| Constant              | Value | Meaning                                                    |
| --------------------- | ----- | ---------------------------------------------------------- |
| `BATCH_SIZE`          | 20    | Rows in the static batch (row 0 = me, the rest are dummies) |
| `TEMPERATURE`         | 0.8   | Logits are divided by this before softmax                  |
| `TOP_K`               | 45    | Only the top-k logits survive, the rest become `-inf`      |
| `MAX_RESPONSE_TOKENS` | 50    | Max tokens generated per prompt                            |
| `MAX_TOKENS`          | 10000 | Total token budget for the whole session                   |

---

## Architecture

### Config (`gpt2/config.py`)

| Field           | Value | Notes                               |
| --------------- | ----- | ----------------------------------- |
| `vocab_size`    | 50257 | GPT-2 BPE vocab (`tiktoken` "gpt2") |
| `ctx_length`    | 1024  | Max tokens the model sees at once   |
| `embedding_dim` | 768   | Hidden size                         |
| `num_head`      | 12    | `head_dim = 768 / 12 = 64`          |
| `num_layer`     | 12    | Number of transformer blocks        |
| `dropout_prob`  | 0.1   |                                     |

Same shape as GPT-2 small (~124M params).

### Forward pass (`gpt2/model.py`)

```
token ids (B, T)
   │
   ▼
token_embed ─────────────── (B, T, 768)
   │   (+ pos_embed if using Learned / Sinusoidal)
   ▼
dropout
   │
   ▼
┌──────────── GPT2Transformer × 12 ────────────┐
│  x ─► LayerNorm ─► Masked MHA ─► Dropout ─(+)─► x
│  x ─► LayerNorm ─► FeedForward ─► Dropout ─(+)─► x
└──────────────────────────────────────────────┘
   │
   ▼
final LayerNorm
   │
   ▼
out_head Linear(768 → 50257) ─── logits (B, T, 50257)
```

- **Pre-norm**: LayerNorm is applied *before* attention / feed forward, and the residual adds the
  un-normalized input back (`transformer.py`). This is what GPT-2 does and it trains more stably than post-norm.
- `self.trfs` is an `nn.ModuleList` (not `nn.Sequential`) because each layer needs its own slice of
  the KV cache: `trf(x, k_cache[i], v_cache[i], pos)`.
- Every `forward` takes `k_cache=None, v_cache=None, pos=0`. Training never passes them, so it behaves
  like a normal transformer.

### Blocks

| Block                 | File                     | What it does                                                                 |
| --------------------- | ------------------------ | ---------------------------------------------------------------------------- |
| Token embedding       | `token_embedding.py`     | `nn.Embedding(vocab_size, embedding_dim)` lookup                             |
| LayerNorm             | `layer_normalization.py` | `(x - mean) / (std + eps)` over the last dim, `eps = 1e-5`                   |
| Feed forward          | `feed_forward.py`        | `Linear(768 → 3072) → ReLU → Linear(3072 → 768)`                             |
| Dropout               | `dropout.py`             | Wraps `nn.Dropout`, auto-disabled by `model.eval()`                          |
| Masked MHA            | `attention.py`           | See [Masked Multi-Head Attention](#masked-multi-head-attention)              |
| Positional embeddings | `positional_embedding.py`| See [Positional Embeddings](#positional-embeddings)                          |

---

## Positional Embeddings

Attention by itself is permutation-invariant, so the model needs position information. Four options
are implemented. **RoPE is currently active.**

| Type                | Where it's applied                          | Learned? | Absolute / Relative |
| ------------------- | ------------------------------------------- | -------- | ------------------- |
| Learned absolute    | Added to token embeddings in `model.py`     | Yes      | Absolute            |
| Sinusoidal          | Added to token embeddings in `model.py`     | No       | Absolute            |
| RoPE                | Rotates `q` and `k` inside attention        | No       | Relative            |
| ALiBi               | Bias subtracted from attention scores       | No       | Relative            |

### How to switch

1. In `gpt2/transformer.py`, uncomment the attention class you want:
   `MaskedMultiHeadAttention` (for Learned / Sinusoidal), `MaskedMultiHeadAttentionWithRoPE`, or
   `MaskedMultiHeadAttentionWithALiBi`.
2. For Learned / Sinusoidal, also uncomment the matching `self.pos_embed = ...` in `GPT2Model.__init__`
   **and** the matching `x += self.pos_embed(...)` line in `GPT2Model.forward`.
3. Retrain. Weights trained with one embedding are not compatible with another.

### Learned absolute

`nn.Embedding(ctx_length, embedding_dim)`, one trainable vector per position. Indexed with
`self.pos[pos : pos + T]`.

### Sinusoidal

Fixed, from *Attention Is All You Need*:

```
theta_i = 10000^(-2i / d)
pe[p, 2i]   = sin(p * theta_i)
pe[p, 2i+1] = cos(p * theta_i)
```

Precomputed for all `ctx_length` positions as a buffer, `forward(token_length, pos)` returns
`pe[pos : pos + token_length]`.

### RoPE (Rotary Position Embedding)

Instead of adding a vector, RoPE **rotates** each pair of dimensions `(even, odd)` of `q` and `k` by an
angle `p * theta_i` that depends on the position `p`:

```
even' = even * cos - odd * sin
odd'  = even * sin + odd * cos
```

Because both `q` and `k` are rotated, the dot product `q_m · k_n` only depends on the **distance
`m - n`**, giving relative position for free. Applied per head (`head_dim = 64`, so 32 angle pairs).
`forward(tensor, pos)` uses `sin/cos[pos : pos + T]`.

### ALiBi (Attention with Linear Biases)

No embedding at all. A penalty proportional to distance is subtracted from each attention score:

```
slope_h  = (2^(-8 / num_head))^h        for h = 1..num_head
score   -= slope_h * (i - j)            (query i, key j)
```

Far-away tokens get penalized more, and each head has a different slope, so some heads look locally
and some look far. `forward(scores, pos)` slices `penalty[:, pos : pos + q_len, :k_len]` because
with a KV cache the score matrix is `(q_len, k_len)`, not square.

### Why every positional embedding takes `pos`

With a KV cache, the decode step only feeds **1 token**, so `token_length` is always 1. Without an
offset, every new token would be treated as position 0. `pos` tells the embedding where the
token actually is in the sequence. `pos` defaults to `0`, so training and non-cached inference are unaffected.

| Phase          | Tensor passed   | Real positions | `[:token_length]` (wrong) | `[pos : pos + token_length]` |
| -------------- | --------------- | -------------- | ------------------------- | ---------------------------- |
| Prefill        | 5 prompt tokens | 0..4           | 0..4 ✅                   | 0..4 ✅                      |
| Decode step 1  | 1 new token     | 5              | 0 ❌                      | 5 ✅                         |
| Decode step 2  | 1 new token     | 6              | 0 ❌                      | 6 ✅                         |

---

## Masked Multi-Head Attention

All three classes in `blocks/attention.py` follow the same steps:

```
x (B, T, 768)
 │ wq, wk, wv  (Linear 768 → 768)
 ▼
q, k, v       (B, T, 768)
 │ reshape
 ▼
              (B, T, 12, 64)
 │ [RoPE: rotate q, k at positions pos..pos+T]
 │ transpose(1, 2)
 ▼
              (B, 12, T, 64)
 │ [KV cache: write k, v at pos..end, then read k, v = cache[:end]]
 ▼
scores = q @ kᵀ / sqrt(head_dim)       (B, 12, T_q, T_k)
 │ causal mask → -inf
 │ [ALiBi: subtract distance penalty]
 │ softmax → dropout
 ▼
cv = weights @ v                      (B, 12, T_q, 64)
 │ transpose + reshape
 ▼
              (B, T, 768)
 │ w0 (Linear 768 → 768)
 ▼
output
```

- **Scale by `sqrt(head_dim)`** (= 8), not `sqrt(embedding_dim)`. The dot product is over `head_dim`
  dimensions, so that is what keeps its variance ~1.
- **Causal mask**: built from `torch.ones`, not from the scores:

  ```python
  causal_mask = torch.triu(
      torch.ones(T_q, T_k, dtype=torch.bool), diagonal=pos + 1
  )
  scores = scores.masked_fill(causal_mask, float("-inf"))
  ```

  Query `i` sits at absolute position `pos + i`, so it may see keys `0 .. pos + i`.
  - Training / prefill (`pos = 0`): standard upper-triangle mask.
  - Decode (`T_q = 1`, `T_k = pos + 1`): nothing is masked, the new token sees all the past.

---

## Training

`gpt2/train.py` + `datasets/custom_dataset.py`

### Data

1. `load_corpus_tokens` reads every `.txt` in `harry_potter/` and `sherlock_holmes/`, tokenizes with
   `tiktoken` GPT-2 BPE (`encode_ordinary`), and appends an `<|endoftext|>` (EOT) token after each book.
2. Tokens are split **80 / 10 / 10** into train / val / test (contiguous, by position).
3. `CustomDataset` slides a window of `ctx_length` over the tokens with `STRIDE = ctx_length`
   (non-overlapping). Each sample is:

   ```
   x = tokens[i     : i + 1024]
   y = tokens[i + 1 : i + 1025]     # x shifted by one = next-token targets
   ```

### Loop

| Setting           | Value                                         |
| ----------------- | --------------------------------------------- |
| Optimizer         | `AdamW`, `lr = 3e-4`                          |
| Loss              | `CrossEntropyLoss` over `(B*T, vocab)` logits |
| Batch size        | 1                                             |
| Epochs            | up to 40                                      |
| Eval interval     | every 50 steps                                |
| Early stopping    | stop after 9 evals with no val improvement    |
| Precision         | `bfloat16` on supported GPUs                  |

- Every eval with a new best val loss saves `gpt2/weights/best_model.pt` and redraws
  `gpt2/plots/train_val_loss.png`.
- Training resumes from `best_model.pt` if it exists.
- At the end, the test loss is printed.

---

## Inference

The three inference scripts share the same loop. Only the model call differs.

### Static batching + chat history

- `BATCH_SIZE` rows run together. Row 0 is my prompt, rows 1..N are `"Dummy prompt i"`. This
  simulates serving several users at once.
- `histories[i]` keeps every token of row `i` across turns (prompt + response), so the model
  sees the whole conversation.
- Each turn, `pad_idxs` **left-pads** all histories with EOT to the same length, then the last
  `ctx_length` tokens are taken as the context window.
  - Left padding keeps every row's *latest* token in the last column, so `logits[:, -1, :]` is the
    next-token prediction for every row.

### Generation loop

```
logits[:, -1, :]                       # last position = next-token prediction
   │ / TEMPERATURE                     # <1 sharpens, >1 flattens
   │ top-k: keep 45 largest, rest -inf
   │ softmax
   ▼
torch.multinomial → next token per row
```

- **Ended rows**: once a row samples EOT, its index is stored in `end_response_idxs`. From then on
  that row is forced to keep producing EOT (`torch.where(ended_mask, ...)`), so the batch stays
  rectangular.
- **Stop when**: every row has ended, or `MAX_RESPONSE_TOKENS` reached, or the session's
  `MAX_TOKENS` budget runs out (KV-cache version also stops when the cache is full).
- **Saving to history**: only `ctx_windows[i, start_response_idx : end_response_idx]` is appended,
  i.e. the response up to and including the first EOT. Trailing forced EOTs are dropped, so padding
  always ends up on the left on the next turn.
- **Token streaming**: row 0's newest token is decoded and printed immediately with `flush=True`.
  The first token has its leading space stripped.

### `inference.py` (no cache)

Every step re-runs the full context window: `model(ctx_windows[:, -ctx_length:])`.
Cost per step grows with the sequence length, and past 1024 tokens the window slides (the oldest
tokens are dropped).

### `inference_real_weight.py`

Same loop, but with `AutoModelForCausalLM.from_pretrained("gpt2")` from Hugging Face. Useful to check
that the sampling / batching / history code works with a model known to be good.

---

## KV Cache

`gpt2/inference_with_kv_cache.py`

### Why

When generating token `t`, the keys and values of tokens `0..t-1` are the same as in the previous
step: they depend only on those tokens. Without a cache they are recomputed every step. With a
cache, each step computes `q, k, v` for **only the new token** and reuses the rest.

### Shape

```python
k_cache = torch.zeros(num_layer, batch, num_head, kv_cache_length, head_dim)
v_cache = same
```

`model.py` passes `k_cache[i]` (a **view**) to layer `i`, so writes inside attention land directly in
the shared cache tensor.

### Two phases

```
Prefill  (once per prompt)
  model(ctx_windows, k_cache, v_cache, pos=0)
  - all T prompt tokens in one parallel pass
  - writes k, v into cache[..., 0:T, :]
  - pos = T

Decode   (once per generated token)
  model(new_token, k_cache, v_cache, pos)
  - input is (B, 1)
  - RoPE rotates it at position pos
  - writes k, v into cache[..., pos, :]
  - attends to cache[..., :pos+1, :]
  - pos += 1
```

Inside attention:

```python
end = pos + token_length
k_cache[..., pos:end, :] = k
v_cache[..., pos:end, :] = v
k = k_cache[..., :end, :]
v = v_cache[..., :end, :]
```

All three attention classes (plain, RoPE, ALiBi) support this.

### Sizing and stopping

- `kv_cache_length = min(ctx_length, prompt_length + MAX_RESPONSE_TOKENS)`, allocating only what this
  turn can use. A full 1024-length cache at batch 20 is ~755 MB (bf16) / ~1.5 GB (fp32).
- The loop stops when `pos >= kv_cache_length`, so the next decode would never write past the end.
  Unlike `inference.py`, it does **not** slide the window. The response just ends.
- The last sampled token is never fed back (the loop breaks before decode), so no compute is wasted.

### Why re-prefill every prompt instead of keeping the cache between turns?

Each new prompt allocates a fresh cache and prefills the whole history from `pos = 0`. Keeping the
cache would skip that, but:

- `pad_idxs` re-pads every history to the **left** each turn, and rows grow by different amounts, so
  a row's tokens shift to different slots than in the old cache. RoPE keys in the cache are also
  already rotated for their old positions.
- Appending to the old cache instead would need **padding in the middle** of sequences (for
  different-length new prompts and for early-ended rows), which needs a pad mask or per-row lengths.

Prefill is one parallel forward pass, cheap compared to decode, and history is capped at 1024 tokens,
so re-prefilling is the simple and always-correct choice for static batching. Reusing caches across
turns makes sense for batch-1 chat or per-sequence caches (vLLM-style serving).

### Verifying it

With greedy decoding (`argmax` instead of sampling), cached and non-cached generation must produce
**identical tokens**. The logits match to within float rounding (~1e-6 in fp32). If they don't,
something is wrong with positions (`pos`) or the causal mask.

---

## Differences From the Original GPT-2

Intentional simplifications / experiments, useful to remember when comparing against the real thing:

| Here                                               | Original GPT-2                                    |
| -------------------------------------------------- | ------------------------------------------------- |
| RoPE (or ALiBi / Sinusoidal) positional encoding   | Learned absolute positional embedding             |
| `ReLU` in feed forward                             | `GELU`                                            |
| LayerNorm without learnable `γ` / `β`, divides by `std + eps` | LayerNorm with `γ` / `β`, divides by `sqrt(var + eps)` |
| `out_head` is a separate `Linear` with bias        | LM head weight tied to token embedding, no bias   |
| No padding mask (pad EOTs are attended to)         | Uses an attention mask for padding                |
| Trained on ~11 books                               | Trained on WebText (~40 GB)                       |

---

## Lessons Learned

- **Build the causal mask from `torch.ones`, not from the scores.**
  `torch.triu(scores, diagonal=1) == 1` only matches scores that happen to be exactly `1.0`, so almost
  nothing gets masked and the model can see future tokens during training.
- **Feed the masked scores to softmax.** Easy to compute `masked_scores` and then accidentally call
  `softmax(scores)`.
- **Anything position-dependent needs `pos` once a KV cache exists**: RoPE angles, ALiBi rows,
  sinusoidal / learned rows, and the causal mask diagonal.
- **Scale attention by `sqrt(head_dim)`**, not `sqrt(embedding_dim)`.
- **`nn.ModuleList` vs `nn.Sequential`**: `Sequential` can only pass one tensor through. As soon as
  layers need extra arguments (cache, `pos`), loop over a `ModuleList`.
- **Left padding** keeps the last column = latest real token for every row, so `logits[:, -1]` works
  for the whole batch.
- **Changing the architecture means retraining.** Checkpoints trained with a broken mask, a
  different scale, or a different positional embedding won't give good output with the fixed code.
