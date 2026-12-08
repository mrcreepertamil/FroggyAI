"""Supervised conversational training for FCT from random initialization.

JSONL format: one object per line with string fields "prompt" and "response".
Only response bytes contribute to the loss; prompt bytes provide context.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from froggy_model import FCT, FCT_VERSION, FCT_ARCHITECTURE, FCT_TOKENIZER


def parse_args():
    parser = argparse.ArgumentParser(description="Teach FCT using prompt/response examples.")
    parser.add_argument("--data", default="model/data/conversations.jsonl")
    parser.add_argument("--out", default="model/checkpoints")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if name == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable.")
    return torch.device(name)


def load_examples(path: Path, block_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if not path.exists():
        raise SystemExit(
            f"Conversation dataset not found: {path}. "
            "Create it using model/data/README.md."
        )

    examples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON on line {line_number}: {exc}") from exc

        prompt = item.get("prompt")
        response = item.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str) or not response.strip():
            raise SystemExit(
                f"Line {line_number} must contain non-empty string fields "
                "'prompt' and 'response'."
            )

        prompt_bytes = prompt.encode("utf-8")
        response_bytes = response.encode("utf-8")
        if len(response_bytes) >= block_size:
            response_bytes = response_bytes[: block_size - 1]
        prompt_capacity = block_size - len(response_bytes)
        prompt_bytes = prompt_bytes[-prompt_capacity:]
        if not prompt_bytes:
            prompt_bytes = b" "

        combined = prompt_bytes + response_bytes
        # Inputs are bytes; targets are the next byte. Ignore prompt targets.
        ids = torch.tensor(list(combined), dtype=torch.long)
        x = torch.zeros(block_size, dtype=torch.long)
        y = torch.full((block_size,), -100, dtype=torch.long)
        length = min(len(ids) - 1, block_size)
        x[:length] = ids[:length]
        y_start = len(prompt_bytes) - 1
        for position in range(max(0, y_start), length):
            y[position] = ids[position + 1]
        if not torch.any(y != -100):
            continue
        examples.append((x, y))

    if len(examples) < 2:
        raise SystemExit("Add at least two valid prompt/response examples.")
    return examples


@torch.no_grad()
def evaluate(model, examples, device, batch_size):
    model.eval()
    order = list(range(len(examples)))
    random.shuffle(order)
    losses = []
    for start in range(0, len(order), batch_size):
        batch = [examples[i] for i in order[start:start + batch_size]]
        x = torch.stack([pair[0] for pair in batch]).to(device)
        y = torch.stack([pair[1] for pair in batch]).to(device)
        _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss):
            losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main():
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.block_size < 8:
        raise SystemExit("steps and batch-size must be positive; block-size must be at least 8.")
    if args.eval_interval < 1:
        raise SystemExit("eval-interval must be positive.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    examples = load_examples(Path(args.data), args.block_size)

    random.shuffle(examples)
    split_at = max(1, int(len(examples) * 0.9))
    train_examples = examples[:split_at]
    validation_examples = examples[split_at:] or examples[-1:]

    config = {
        "vocab_size": 256,
        "block_size": args.block_size,
        "n_embd": args.n_embd,
        "n_head": args.n_head,
        "n_layer": args.n_layer,
        "dropout": args.dropout,
    }
    model = FCT(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Training FCT conversationally from random weights on {device}.")
    print(f"Examples: {len(train_examples)} train, {len(validation_examples)} validation")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_loss = math.inf
    for step in range(1, args.steps + 1):
        batch = random.choices(train_examples, k=args.batch_size)
        x = torch.stack([pair[0] for pair in batch]).to(device)
        y = torch.stack([pair[1] for pair in batch]).to(device)

        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            val_loss = evaluate(model, validation_examples, device, args.batch_size)
            print(f"step {step:>6} | train loss {loss.item():.4f} | validation loss {val_loss:.4f}")
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_config": config,
                        "step": step,
                        "validation_loss": best_loss,
                        "model_name": "FCT",
                        "model_version": FCT_VERSION,
                        "architecture": FCT_ARCHITECTURE,
                        "checkpoint_format": 1,
                        "model_full_name": "Froggy Conversation Transformer",
                        "training": "from-scratch-supervised-conversation",
                        "pretrained_weights": False,
                        "tokenizer": FCT_TOKENIZER,
                    },
                    out / "fct-chat.pt",
                )
                (out / "fct-chat-info.json").write_text(
                    json.dumps(
                        {
                            "name": "FCT",
                            "version": FCT_VERSION,
                            "architecture": FCT_ARCHITECTURE,
                            "checkpoint_format": 1,
                            "full_name": "Froggy Conversation Transformer",
                            "training": "from-scratch-supervised-conversation",
                            "pretrained_weights": False,
                            "tokenizer": FCT_TOKENIZER,
                            "examples": len(examples),
                            "step": step,
                            "validation_loss": best_loss,
                            "model_config": config,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    print(f"Best conversational checkpoint saved to {out / 'fct-chat.pt'}")


if __name__ == "__main__":
    main()
