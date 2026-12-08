"""Train FCT (Froggy Conversation Transformer) from random initialization."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from froggy_model import FCT, FCT_VERSION, FCT_ARCHITECTURE, FCT_TOKENIZER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FCT from scratch.")
    parser.add_argument("--data", default="model/data/train.txt", help="UTF-8 training text file")
    parser.add_argument("--out", default="model/checkpoints", help="Checkpoint output directory")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        if requested == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, eval_batches, device):
    model.eval()
    results = {}
    for name, data in (("train", train_data), ("validation", val_data)):
        losses = []
        for _ in range(eval_batches):
            starts = torch.randint(len(data) - block_size - 1, (batch_size,))
            x = torch.stack([data[i : i + block_size] for i in starts])
            y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
            _, loss = model(x.to(device), y.to(device))
            losses.append(float(loss.item()))
        results[name] = sum(losses) / len(losses)
    model.train()
    return results


def main() -> None:
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.block_size < 8:
        raise SystemExit("steps and batch-size must be positive; block-size must be at least 8.")
    if args.eval_interval < 1 or args.eval_batches < 1:
        raise SystemExit("eval-interval and eval-batches must be positive.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(
            f"Training data not found: {data_path}\n"
            "Create it using the instructions in model/data/README.md."
        )

    raw = data_path.read_bytes()
    if len(raw) < args.block_size * 4:
        raise SystemExit(
            f"Training file is only {len(raw)} bytes. Add more text; "
            f"at least {args.block_size * 4} bytes are required."
        )

    tokens = torch.tensor(list(raw), dtype=torch.long)
    split = int(len(tokens) * 0.9)
    train_data, val_data = tokens[:split], tokens[split:]
    if len(val_data) <= args.block_size or len(train_data) <= args.block_size:
        raise SystemExit("Training text is too short for the selected block size.")

    device = choose_device(args.device)
    model_config = {
        "vocab_size": 256,
        "block_size": args.block_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "dropout": args.dropout,
    }
    model = FCT(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training FCT (Froggy Conversation Transformer) from random initialization on {device}.")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training bytes: {len(train_data):,}; validation bytes: {len(val_data):,}")

    best_validation = math.inf
    for step in range(1, args.steps + 1):
        starts = torch.randint(len(train_data) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([train_data[i : i + args.block_size] for i in starts]).to(device)
        y = torch.stack([train_data[i + 1 : i + args.block_size + 1] for i in starts]).to(device)

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(
                model, train_data, val_data, args.batch_size,
                args.block_size, args.eval_batches, device
            )
            print(
                f"step {step:>6} | train loss {metrics['train']:.4f} "
                f"| validation loss {metrics['validation']:.4f}"
            )
            if metrics["validation"] < best_validation:
                best_validation = metrics["validation"]
                checkpoint = {
                    "model_state": model.state_dict(),
                    "model_config": model_config,
                    "step": step,
                    "validation_loss": best_validation,
                    "model_name": "FCT",
                    "model_version": FCT_VERSION,
                    "architecture": FCT_ARCHITECTURE,
                    "checkpoint_format": 1,
                    "model_full_name": "Froggy Conversation Transformer",
                    "training": "from-scratch",
                    "tokenizer": FCT_TOKENIZER,
                }
                torch.save(checkpoint, output_dir / "fct.pt")
                (output_dir / "model-info.json").write_text(
                    json.dumps(
                        {
                            "name": "FCT",
                            "version": FCT_VERSION,
                            "architecture": FCT_ARCHITECTURE,
                            "checkpoint_format": 1,
                            "full_name": "Froggy Conversation Transformer",
                            "training": "from-scratch",
                            "pretrained_weights": False,
                            "tokenizer": "utf8-byte-v1",
                            "step": step,
                            "validation_loss": best_validation,
                            "model_config": model_config,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    print(f"Best FCT checkpoint saved to {output_dir / 'fct.pt'}")


if __name__ == "__main__":
    main()
