"""Self-supervised next-byte pretraining for FCT.

Train on a UTF-8 text corpus you created or are licensed to use, then
supervised-fine-tune the resulting checkpoint with train_chat.py.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from froggy_model import (
    FCT, FCT_VERSION, FCT_ARCHITECTURE, FCT13_VERSION,
    FCT13_ARCHITECTURE, FCT_TOKENIZER,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain FCT on raw text with next-byte prediction.")
    parser.add_argument("--data", required=True, help="UTF-8 text corpus.")
    parser.add_argument("--out", default="model/experiments/pretrain")
    parser.add_argument("--architecture", choices=("fct-1.2", "fct-2.0", "fct-1.3-moe"), default="fct-1.2")
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--moe-top-k", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--mtp-depth", type=int, default=2, help="Auxiliary future-byte heads (0 disables MTP).")
    parser.add_argument("--mtp-loss-weight", type=float, default=0.2)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def choose_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is unavailable.")
    return torch.device(name)


def split_corpus(data: bytes, validation_ratio: float, test_ratio: float, block_size: int):
    if validation_ratio <= 0 or test_ratio <= 0 or validation_ratio + test_ratio >= 0.5:
        raise SystemExit("Validation and test ratios must be positive and sum to less than 0.5.")
    validation_size = max(block_size + 1, int(len(data) * validation_ratio))
    test_size = max(block_size + 1, int(len(data) * test_ratio))
    train_size = len(data) - validation_size - test_size
    if train_size <= block_size:
        raise SystemExit(
            f"Corpus is too small ({len(data):,} bytes). Need enough text for three "
            f"separate splits, each longer than the {block_size}-byte context."
        )
    return data[:train_size], data[train_size:train_size + validation_size], data[-test_size:]


def make_batch(corpus: torch.Tensor, batch_size: int, block_size: int, device):
    starts = torch.randint(0, len(corpus) - block_size, (batch_size,))
    x = torch.stack([corpus[int(start):int(start) + block_size] for start in starts])
    y = torch.stack([corpus[int(start) + 1:int(start) + block_size + 1] for start in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate(model, corpus, batch_size, block_size, device, batches=20):
    model.eval()
    losses = []
    for _ in range(batches):
        x, y = make_batch(corpus, batch_size, block_size, device)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def main():
    args = parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.eval_interval < 1:
        raise SystemExit("steps, batch-size, accumulation steps, and eval-interval must be positive.")
    if args.block_size < 8 or args.n_embd % args.n_head:
        raise SystemExit("block-size must be at least 8 and n-embd must be divisible by n-head.")
    if args.warmup_steps < 0:
        raise SystemExit("warmup-steps cannot be negative.")
    if args.mtp_depth < 0 or args.mtp_loss_weight < 0:
        raise SystemExit("mtp-depth and mtp-loss-weight cannot be negative.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"Text corpus not found: {data_path}")
    raw = data_path.read_bytes()
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"Corpus must be valid UTF-8: {exc}") from exc
    train_bytes, validation_bytes, test_bytes = split_corpus(
        raw, args.validation_ratio, args.test_ratio, args.block_size
    )
    to_tensor = lambda chunk: torch.tensor(list(chunk), dtype=torch.long)
    train_data, validation_data, test_data = map(
        to_tensor, (train_bytes, validation_bytes, test_bytes)
    )

    if args.architecture == "fct-1.3-moe":
        if args.num_experts < 2 or not 1 <= args.moe_top_k <= args.num_experts:
            raise SystemExit("FCT 1.3 requires at least two experts and valid moe-top-k.")
        config = {
            "vocab_size": 256, "block_size": args.block_size, "n_embd": args.n_embd,
            "n_head": args.n_head, "n_layer": args.n_layer, "dropout": args.dropout,
            "num_experts": args.num_experts, "moe_aux_loss_weight": 0.01,
            "moe_top_k": args.moe_top_k, "final_norm": "rmsnorm",
            "mtp_depth": args.mtp_depth, "mtp_loss_weight": args.mtp_loss_weight,
        }
        architecture, version = FCT13_ARCHITECTURE, FCT13_VERSION
    else:
        config = {
            "vocab_size": 256, "block_size": args.block_size, "n_embd": args.n_embd,
            "n_head": args.n_head, "n_layer": args.n_layer, "dropout": args.dropout,
            "mtp_depth": args.mtp_depth, "mtp_loss_weight": args.mtp_loss_weight,
        }
        architecture, version = FCT_ARCHITECTURE, FCT_VERSION

    device = choose_device(args.device)
    model = FCT(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"FCT {version} next-byte pretraining on {device}")
    print(f"Corpus: {len(raw):,} bytes | train {len(train_bytes):,} | validation {len(validation_bytes):,} | test {len(test_bytes):,}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    best_validation = math.inf
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        train_loss = 0.0
        for _ in range(args.gradient_accumulation_steps):
            x, y = make_batch(train_data, args.batch_size, args.block_size, device)
            _, loss = model(x, y)
            (loss / args.gradient_accumulation_steps).backward()
            train_loss += float(loss.detach().item()) / args.gradient_accumulation_steps
        if args.warmup_steps and step <= args.warmup_steps:
            scale = step / args.warmup_steps
        else:
            span = max(1, args.steps - args.warmup_steps)
            progress = min(1.0, max(0.0, (step - args.warmup_steps) / span))
            scale = 0.1 + 0.9 * (0.5 * (1.0 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * scale
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            validation_loss = evaluate(model, validation_data, args.batch_size, args.block_size, device)
            print(f"step {step:>7} | train {train_loss:.4f} | validation {validation_loss:.4f}")
            if validation_loss < best_validation:
                best_validation = validation_loss
                checkpoint = {
                    "model_state": model.state_dict(), "model_config": config,
                    "step": step, "validation_loss": best_validation,
                    "model_name": "FCT", "model_version": version,
                    "architecture": architecture, "checkpoint_format": 2,
                    "model_full_name": "Froggy Conversation Transformer",
                    "training": "self-supervised-next-byte-pretraining",
                    "pretrained_weights": False, "tokenizer": FCT_TOKENIZER,
                    "corpus_bytes": len(raw), "corpus_sha256": __import__("hashlib").sha256(raw).hexdigest(),
                    "data_split_seed": args.seed,
                }
                torch.save(checkpoint, out / "fct-pretrain.pt")
                info = {key: value for key, value in checkpoint.items() if key != "model_state"}
                (out / "fct-pretrain-info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    best = torch.load(out / "fct-pretrain.pt", map_location=device, weights_only=True)
    model.load_state_dict(best["model_state"], strict=True)
    test_loss = evaluate(model, test_data, args.batch_size, args.block_size, device)
    print(f"Held-out test loss: {test_loss:.4f}")
    print(f"Pretraining checkpoint saved to {out / 'fct-pretrain.pt'}")


if __name__ == "__main__":
    main()
