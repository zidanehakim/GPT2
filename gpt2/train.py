from pathlib import Path

import tiktoken
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader

from datasets.custom_dataset import CustomDataset, load_corpus_tokens
from gpt2.config import GPT2Config
from gpt2.model import GPT2Model

DIR = Path(__file__).resolve().parent

cfg = GPT2Config()

BATCH_SIZE = 2
LEARNING_RATE = 1e-3
EPOCHS = 2
STRIDE = cfg.ctx_length

EVAL_INTERVAL = 5
EVAL_ITERS = 10
PATIENCE = 10

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = (
    torch.bfloat16
    if device.type == "cuda" and torch.cuda.is_bf16_supported()
    else torch.float32
)
print("Train")
print(f"Device: {device}")
print(f"Dtype: {dtype}\n")


def evaluate_model(
    model: nn.Module, dataloader: DataLoader, criterion: CrossEntropyLoss
) -> torch.Tensor:
    model.eval()

    losses = []
    count = 0

    with torch.inference_mode():
        if count < EVAL_ITERS:
            for inputs, targets in dataloader:
                logits = model(inputs)
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )
                losses.append(loss)
                count += 1

    return losses


# Static batching
# Token streaming
if __name__ == "__main__":
    model = GPT2Model(cfg).to(device, dtype=dtype)
    state_dict = torch.load(
        DIR / "weights" / "best_model.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict=state_dict)
    # model = GPT2ModelWithSinusoidal(cfg).to(device, dtype=dtype)
    tokenizer = tiktoken.get_encoding("gpt2")
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = CrossEntropyLoss()

    tokens = load_corpus_tokens(tokenizer)
    n = len(tokens)

    train_end = int(TRAIN_RATIO * n)
    val_end = train_end + int(VAL_RATIO * n)

    train_tokens = tokens[:train_end]
    val_tokens = tokens[train_end:val_end]
    test_tokens = tokens[val_end:]

    train_dataset = CustomDataset(device, train_tokens, cfg.ctx_length, STRIDE)
    val_dataset = CustomDataset(device, val_tokens, cfg.ctx_length, STRIDE)
    test_dataset = CustomDataset(
        device,
        test_tokens,
        cfg.ctx_length,
        STRIDE,
    )
    print(
        f"Total: {n}, Train: {len(train_tokens)}, Val: {len(val_tokens)}, Test: {len(test_tokens)}"
    )

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )

    weights_dir = DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = weights_dir / "best_model.pt"

    best_val_loss = float("inf")
    bad_evals = 0
    should_stop = False

    backprop_count = 0

    for epoch in range(EPOCHS):
        if should_stop:
            break

        print(f"\nEPOCH {epoch}")

        loss_batches = 0

        for inputs, targets in train_dataloader:
            model.train()
            optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            loss.backward()
            optimizer.step()

            backprop_count += 1
            print(f"Backprop {backprop_count}")

            if backprop_count % EVAL_INTERVAL == 0:
                losses = evaluate_model(model, val_dataloader, criterion)
                val_loss = sum(losses) / len(losses)
                eval_count = backprop_count // EVAL_INTERVAL

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    bad_evals = 0
                    torch.save(model.state_dict(), best_ckpt_path)
                    print(
                        f"Eval {eval_count}: val_loss={val_loss:.4f} -> NEW BEST (saved)"
                    )
                else:
                    bad_evals += 1
                    print(
                        f"Eval {eval_count}: val_loss={val_loss:.4f} "
                        f"(best={best_val_loss:.4f}, no improvement {bad_evals}/{PATIENCE})"
                    )

                    if bad_evals >= PATIENCE:
                        print("Early stopping triggered.")
                        should_stop = True
                        break

    losses = evaluate_model(model, test_dataloader, criterion)
    loss_avg = sum(losses) / len(losses)

    print(f"Test Loss: {loss_avg}")

    if not should_stop:
        torch.save(model.state_dict(), DIR / "weights" / "best_model.pt")
