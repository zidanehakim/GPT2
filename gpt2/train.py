from pathlib import Path

import matplotlib.pyplot as plt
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

BATCH_SIZE = 1
LEARNING_RATE = 3e-4
EPOCHS = 40
STRIDE = cfg.ctx_length

EVAL_INTERVAL = 50
EVAL_ITERS = 10
PATIENCE = 9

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
        for inputs, targets in dataloader:
            if count >= EVAL_ITERS:
                break
            logits = model(inputs)
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
            losses.append(loss)
            count += 1

    return losses


def plot_val_train_losses(all_val_loss: list[float], all_train_loss: list[float]):
    # Validation and Train Losses graph
    train_val_loss_path = DIR / "plots" / "train_val_loss.png"
    train_val_loss_path.parent.mkdir(parents=True, exist_ok=True)
    x = range(1, len(all_val_loss) + 1)

    # One plot
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    ax.plot(x, all_train_loss, label="Train Loss", linewidth=2)
    ax.plot(x, all_val_loss, label="Val Loss", linewidth=2, marker="o")

    ax.set_title("Training vs. Validation Loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(train_val_loss_path, dpi=150)
    plt.close(fig)


# Static batching
# Token streaming
if __name__ == "__main__":
    model = GPT2Model(cfg).to(device, dtype=dtype)
    model_path = DIR / "weights" / "best_model.pt"
    if model_path.exists():
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict=state_dict)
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

    all_val_loss = []
    all_train_loss = []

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
                val_losses = evaluate_model(model, val_dataloader, criterion)
                train_losses = evaluate_model(model, train_dataloader, criterion)

                val_loss = sum(val_losses) / len(val_losses)
                train_loss = sum(train_losses) / len(train_losses)

                all_val_loss.append(val_loss.detach().cpu().float().item())
                all_train_loss.append(train_loss.detach().cpu().float().item())

                eval_count = backprop_count // EVAL_INTERVAL

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    bad_evals = 0
                    torch.save(model.state_dict(), best_ckpt_path)
                    plot_val_train_losses(all_val_loss, all_train_loss)
                    print(
                        f"Eval {eval_count}: train,loss={train_loss:.4f}, val_loss={val_loss:.4f} -> NEW BEST (saved)"
                    )
                else:
                    bad_evals += 1
                    print(
                        f"Eval {eval_count}: train,loss={train_loss:.4f}, val_loss={val_loss:.4f} "
                        f"(best={best_val_loss:.4f}, no improvement {bad_evals}/{PATIENCE})"
                    )

                    if bad_evals >= PATIENCE:
                        print("Early stopping triggered.")
                        should_stop = True
                        break

    test_losses = evaluate_model(model, test_dataloader, criterion)
    test_loss = sum(test_losses) / len(test_losses)

    print(f"Test Loss: {test_loss}")

    if not should_stop:
        torch.save(model.state_dict(), DIR / "weights" / "best_model.pt")
        plot_val_train_losses(all_val_loss, all_train_loss)
