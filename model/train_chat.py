"""Supervised conversational training for FCT.

JSONL format: one object per line with string fields "prompt" and "response".
Only response bytes contribute to the loss; prompt bytes provide context.

Use --init-checkpoint to continue training an existing compatible FCT checkpoint.
Without it, training starts from random weights.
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
    parser = argparse.ArgumentParser(description="Train FCT on prompt/response examples.")
    parser.add_argument("--data", default="model/data/conversations.jsonl")
    parser.add_argument("--out", default="model/checkpoints")
    parser.add_argument(
        "--init-checkpoint",
        default=None,
        help="Optional compatible FCT checkpoint to continue training from. "
             "If omitted, FCT starts with random weights.",
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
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


def resolve_model_config(args, checkpoint):
    defaults = {
        "vocab_size": 256,
        "block_size": 128,
        "n_embd": 128,
        "n_head": 4,
        "n_layer": 4,
        "dropout": 0.1,
    }
    if checkpoint is not None:
        saved = checkpoint.get("model_config")
        if not isinstance(saved, dict):
            raise SystemExit("The checkpoint has no model_config; cannot safely continue training.")
        config = {**defaults, **saved}
        if config["vocab_size"] != 256:
            raise SystemExit("This trainer only supports the current 256-ID UTF-8 byte tokenizer.")
        if checkpoint.get("tokenizer", FCT_TOKENIZER) != FCT_TOKENIZER:
            raise SystemExit("Checkpoint tokenizer is incompatible with this FCT trainer.")
        for name in ("block_size", "n_embd", "n_head", "n_layer"):
            requested = getattr(args, name)
            if requested is not None and requested != config[name]:
                raise SystemExit(
                    f"--{name.replace('_', '-')}={requested} does not match the "
                    f"checkpoint value {config[name]}. Continuing training must keep "
                    "the checkpoint architecture unchanged."
                )
        config["dropout"] = args.dropout if args.dropout is not None else config["dropout"]
        return config

    for name in ("block_size", "n_embd", "n_head", "n_layer", "dropout"):
        if getattr(args, name) is not None:
            defaults[name] = getattr(args, name)
    return defaults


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
    if args.steps < 1 or args.batch_size < 1:
        raise SystemExit("steps and batch-size must be positive.")
    if args.eval_interval < 1:
        raise SystemExit("eval-interval must be positive.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    checkpoint = None
    if args.init_checkpoint:
        checkpoint_path = Path(args.init_checkpoint)
        if not checkpoint_path.is_file():
            raise SystemExit(f"Initial checkpoint not found: {checkpoint_path}")
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise SystemExit(f"Could not safely read initial checkpoint: {exc}") from exc
        if not isinstance(checkpoint, dict) or "model_state" not in checkpoint:
            raise SystemExit("Initial checkpoint is not a supported FCT training checkpoint.")

    config = resolve_model_config(args, checkpoint)
    if config["block_size"] < 8:
        raise SystemExit("block-size must be at least 8.")

    examples = load_examples(Path(args.data), config["block_size"])
    random.shuffle(examples)
    split_at = max(1, int(len(examples) * 0.9))
    train_examples = examples[:split_at]
    validation_examples = examples[split_at:] or examples[-1:]

    device = choose_device(args.device)
    model = FCT(**config).to(device)
    if checkpoint is not None:
        try:
            model.load_state_dict(checkpoint["model_state"], strict=True)
        except (RuntimeError, KeyError) as exc:
            raise SystemExit(f"Checkpoint weights do not match its saved configuration: {exc}") from exc

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mode = "continuing from checkpoint" if checkpoint is not None else "from random initialization"
    print(f"Training FCT {mode} on {device}.")
    print(f"Examples: {len(train_examples)} train, {len(validation_examples)} validation")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Model config: {json.dumps(config, sort_keys=True)}")
    if len(examples) < 100:
        print("WARNING: Very small dataset; validation results will be noisy and overfitting is likely.")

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
            print(
                f"step {step:>6} | train loss {loss.item():.4f} "
                f"| validation loss {val_loss:.4f}"
            )
            if val_loss < best_loss:
                best_loss = val_loss
                metadata = {
                    "model_state": model.state_dict(),
                    "model_config": config,
                    "step": step,
                    "validation_loss": best_loss,
                    "model_name": "FCT",
                    "model_version": FCT_VERSION,
                    "architecture": FCT_ARCHITECTURE,
                    "checkpoint_format": 1,
                    "model_full_name": "Froggy Conversation Transformer",
                    "training": (
                        "continued-supervised-conversation"
                        if checkpoint is not None
                        else "from-scratch-supervised-conversation"
                    ),
                    "pretrained_weights": False,
                    "tokenizer": FCT_TOKENIZER,
                    "examples": len(examples),
                }
                if args.init_checkpoint:
                    metadata["initialized_from"] = str(Path(args.init_checkpoint))
                torch.save(metadata, out / "fct-chat.pt")
                (out / "fct-chat-info.json").write_text(
                    json.dumps(
                        {key: value for key, value in metadata.items() if key != "model_state"},
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    print(f"Best conversational checkpoint saved to {out / 'fct-chat.pt'}")


if __name__ == "__main__":
    main()
