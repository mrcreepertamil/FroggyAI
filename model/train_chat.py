"""Supervised conversational training for FCT.

JSONL format: one object per line with string fields "prompt" and "response".
Only response bytes contribute to the loss; prompt bytes provide context.
Scratch runs default to FCT 1.2; an optional FCT 1.3 sparse-MoE experiment is
available with --architecture fct-1.3-moe. Compatible FCT 1.0 checkpoints
remain loadable for legacy continuation.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from prompt_format import format_history_prompt

from froggy_model import (
    FCT, LegacyFCT, FCT_VERSION, FCT_ARCHITECTURE,
    LEGACY_ARCHITECTURE, LEGACY_VERSION, FCT_TOKENIZER,
    FCT13_VERSION, FCT13_ARCHITECTURE,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train FCT on prompt/response examples.")
    parser.add_argument("--data", default="model/data/conversations.jsonl")
    parser.add_argument("--out", default="model/checkpoints")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--architecture", choices=("fct-1.2", "fct-2.0", "fct-1.3-moe"), default=None)
    parser.add_argument("--num-experts", type=int, default=None,
                        help="Expert count for a new FCT 1.3 run (default: 4).")
    parser.add_argument("--moe-top-k", type=int, default=2,
                        help="Experts selected per token in FCT 1.3 (default: 2).")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1,
                        help="Micro-batches per optimizer update.")
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="Linear learning-rate warmup steps.")
    parser.add_argument("--min-learning-rate-ratio", type=float, default=0.1,
                        help="Cosine schedule floor as a fraction of the peak learning rate.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--n-embd", type=int, default=None)
    parser.add_argument("--n-head", type=int, default=None)
    parser.add_argument("--n-layer", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--mtp-depth", type=int, default=0, help="Auxiliary future-byte heads for a new model.")
    parser.add_argument("--mtp-loss-weight", type=float, default=0.2)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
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
        "vocab_size": 256, "block_size": 512, "n_embd": 128,
        "n_head": 4, "n_layer": 4, "dropout": 0.1,
        "mtp_depth": 0, "mtp_loss_weight": 0.2,
    }
    if checkpoint is None:
        requested_architecture = getattr(args, "architecture", None) or "fct-1.2"
        for name in ("block_size", "n_embd", "n_head", "n_layer", "dropout"):
            if getattr(args, name, None) is not None:
                defaults[name] = getattr(args, name)
        defaults["mtp_depth"] = args.mtp_depth
        defaults["mtp_loss_weight"] = args.mtp_loss_weight
        if defaults["mtp_depth"] < 0 or defaults["mtp_loss_weight"] < 0:
            raise SystemExit("--mtp-depth and --mtp-loss-weight cannot be negative.")
        if requested_architecture == "fct-1.3-moe":
            requested_experts = getattr(args, "num_experts", None)
            defaults["num_experts"] = 4 if requested_experts is None else requested_experts
            defaults["moe_aux_loss_weight"] = 0.01
            defaults["moe_top_k"] = getattr(args, "moe_top_k", 2)
            defaults["final_norm"] = "rmsnorm"
            if not 1 <= defaults["moe_top_k"] <= defaults["num_experts"]:
                raise SystemExit("--moe-top-k must be between 1 and --num-experts.")
            if defaults["num_experts"] < 2:
                raise SystemExit("--num-experts must be at least 2 for FCT 1.3.")
        elif getattr(args, "num_experts", None) is not None:
            raise SystemExit("--num-experts is only available with --architecture fct-1.3-moe.")
        return defaults

    saved = checkpoint.get("model_config")
    if not isinstance(saved, dict):
        raise SystemExit("The checkpoint has no model_config; cannot safely continue training.")
    architecture = checkpoint.get("architecture")
    if architecture not in (None, LEGACY_ARCHITECTURE, FCT_ARCHITECTURE, FCT13_ARCHITECTURE):
        raise SystemExit(f"Unsupported checkpoint architecture: {architecture}")
    requested_architecture = getattr(args, "architecture", None)
    expected_architecture = {"fct-1.2": FCT_ARCHITECTURE, "fct-2.0": FCT_ARCHITECTURE,
                             "fct-1.3-moe": FCT13_ARCHITECTURE}.get(requested_architecture)
    if expected_architecture is not None and architecture not in (expected_architecture, None):
        raise SystemExit("A checkpoint's architecture cannot be changed during fine-tuning.")
    if checkpoint.get("tokenizer", FCT_TOKENIZER) != FCT_TOKENIZER:
        raise SystemExit("Checkpoint tokenizer is incompatible with this FCT trainer.")
    config = {**defaults, **saved}
    if architecture == FCT13_ARCHITECTURE:
        config.setdefault("num_experts", 4)
        config.setdefault("moe_aux_loss_weight", 0.01)
        config.setdefault("moe_top_k", 2)
        config.setdefault("final_norm", "rmsnorm")
        if not 1 <= config["moe_top_k"] <= config["num_experts"]:
            raise SystemExit("FCT 1.3 moe_top_k must be between 1 and num_experts.")
        if config["num_experts"] < 2:
            raise SystemExit("FCT 1.3 checkpoints must configure at least two experts.")
    if config["vocab_size"] != 256:
        raise SystemExit("This trainer only supports the current 256-ID UTF-8 byte tokenizer.")
    for name in ("block_size", "n_embd", "n_head", "n_layer"):
        requested = getattr(args, name)
        if requested is not None and requested != config[name]:
            raise SystemExit(
                f"--{name.replace('_', '-')}={requested} does not match checkpoint "
                f"value {config[name]}; checkpoint architecture must stay unchanged."
            )
    config["dropout"] = args.dropout if args.dropout is not None else config["dropout"]
    return config


def load_examples(path: Path, block_size: int, return_groups: bool = False):
    """Load simple prompt/response rows or full multi-turn conversations."""
    if not path.exists():
        raise SystemExit(f"Conversation dataset not found: {path}. Create it using model/data/README.md.")
    examples, groups = [], []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON on line {line_number}: {exc}") from exc
        group_id = str(item.get("conversation_id") or f"row-{line_number}")
        pairs = []
        if "messages" in item:
            messages = item["messages"]
            if not isinstance(messages, list) or len(messages) < 2:
                raise SystemExit(f"Line {line_number}: messages must be a list with at least two turns.")
            history = []
            for message in messages:
                if not isinstance(message, dict):
                    raise SystemExit(f"Line {line_number}: each message must be an object.")
                role, content = message.get("role"), message.get("content")
                if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
                    raise SystemExit(f"Line {line_number}: messages need role user/assistant and non-empty content.")
                if role == "assistant":
                    if not any(previous_role == "user" for previous_role, _ in history):
                        raise SystemExit(f"Line {line_number}: assistant turn has no preceding user message.")
                    prompt = format_history_prompt(history)
                    pairs.append((prompt, content))
                history.append((role, content))
        else:
            prompt, response = item.get("prompt"), item.get("response")
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(response, str) or not response.strip():
                raise SystemExit(f"Line {line_number} must contain non-empty prompt and response strings.")
            pairs.append((prompt, response))

        for prompt, response in pairs:
            prompt_bytes, response_bytes = prompt.encode("utf-8"), response.encode("utf-8")
            if len(response_bytes) >= block_size:
                response_bytes = response_bytes[:block_size - 1]
            prompt_bytes = prompt_bytes[-(block_size - len(response_bytes)):]
            if not prompt_bytes:
                prompt_bytes = b" "
            ids = torch.tensor(list(prompt_bytes + response_bytes), dtype=torch.long)
            x = torch.zeros(block_size, dtype=torch.long)
            y = torch.full((block_size,), -100, dtype=torch.long)
            length = min(len(ids) - 1, block_size)
            x[:length] = ids[:length]
            for position in range(len(prompt_bytes) - 1, length):
                y[position] = ids[position + 1]
            if torch.any(y != -100):
                examples.append((x, y))
                groups.append(group_id)
    if len(examples) < 3 or len(set(groups)) < 3:
        raise SystemExit("Add at least three examples from at least three separate conversations/rows.")
    return (examples, groups) if return_groups else examples


def split_examples(examples, groups, seed: int, validation_ratio: float, test_ratio: float):
    """Split by conversation ID to prevent turns from one chat leaking across splits."""
    if validation_ratio <= 0 or test_ratio <= 0 or validation_ratio + test_ratio >= 0.8:
        raise SystemExit("validation-ratio and test-ratio must be positive and sum to less than 0.8.")
    unique_groups = list(dict.fromkeys(groups))
    if len(unique_groups) < 3:
        raise SystemExit("At least three distinct conversation groups are required.")
    random.Random(seed).shuffle(unique_groups)
    validation_count = max(1, round(len(unique_groups) * validation_ratio))
    test_count = max(1, round(len(unique_groups) * test_ratio))
    while validation_count + test_count >= len(unique_groups):
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            raise SystemExit("Not enough distinct conversations for train/validation/test.")
    validation_groups = set(unique_groups[:validation_count])
    test_groups = set(unique_groups[validation_count:validation_count + test_count])
    train = [example for example, group in zip(examples, groups) if group not in validation_groups | test_groups]
    validation = [example for example, group in zip(examples, groups) if group in validation_groups]
    test = [example for example, group in zip(examples, groups) if group in test_groups]
    return train, validation, test


@torch.no_grad()
def evaluate(model, examples, device, batch_size):
    model.eval()
    losses = []
    for start in range(0, len(examples), batch_size):
        batch = examples[start:start + batch_size]
        x = torch.stack([pair[0] for pair in batch]).to(device)
        y = torch.stack([pair[1] for pair in batch]).to(device)
        _, loss = model(x, y)
        if loss is not None and torch.isfinite(loss):
            losses.append(loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def main():
    args = parse_args()
    if (args.steps < 1 or args.batch_size < 1 or args.eval_interval < 1
            or args.gradient_accumulation_steps < 1 or args.warmup_steps < 0):
        raise SystemExit("steps, batch-size, eval-interval, and accumulation must be positive; warmup cannot be negative.")
    if not 0.0 <= args.min_learning_rate_ratio <= 1.0:
        raise SystemExit("min-learning-rate-ratio must be between 0 and 1.")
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
    if checkpoint:
        architecture = checkpoint.get("architecture")
    else:
        architecture = (FCT13_ARCHITECTURE if (args.architecture or "fct-1.2") == "fct-1.3-moe"
                        else FCT_ARCHITECTURE)
    legacy = architecture in (None, LEGACY_ARCHITECTURE) if checkpoint else False
    model_class = LegacyFCT if legacy else FCT
    if legacy:
        architecture, version = LEGACY_ARCHITECTURE, LEGACY_VERSION
    elif architecture == FCT13_ARCHITECTURE:
        version = FCT13_VERSION
    else:
        architecture, version = FCT_ARCHITECTURE, FCT_VERSION

    examples, groups = load_examples(Path(args.data), config["block_size"], return_groups=True)
    train_examples, validation_examples, test_examples = split_examples(
        examples, groups, args.seed, args.validation_ratio, args.test_ratio
    )
    device = choose_device(args.device)
    model = model_class(**config).to(device)
    if checkpoint is not None:
        try:
            model.load_state_dict(checkpoint["model_state"], strict=True)
        except (RuntimeError, KeyError) as exc:
            raise SystemExit(f"Checkpoint weights do not match its saved configuration: {exc}") from exc

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mode = "continuing from checkpoint" if checkpoint is not None else "from random initialization"
    print(f"Training FCT {version} {mode} on {device}.")
    print(f"Architecture: {architecture}")
    print(f"Examples: {len(train_examples)} train, {len(validation_examples)} validation, {len(test_examples)} test")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Model config: {json.dumps(config, sort_keys=True)}")
    if len(examples) < 100:
        print("WARNING: Very small dataset; validation results will be noisy and overfitting is likely.")

    best_loss = math.inf
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        accumulated_loss = 0.0
        for _micro_step in range(args.gradient_accumulation_steps):
            batch = random.choices(train_examples, k=args.batch_size)
            x = torch.stack([pair[0] for pair in batch]).to(device)
            y = torch.stack([pair[1] for pair in batch]).to(device)
            _, loss = model(x, y)
            (loss / args.gradient_accumulation_steps).backward()
            accumulated_loss += loss.detach().item() / args.gradient_accumulation_steps

        if args.warmup_steps and step <= args.warmup_steps:
            lr_scale = step / args.warmup_steps
        else:
            decay_span = max(1, args.steps - args.warmup_steps)
            progress = min(1.0, max(0.0, (step - args.warmup_steps) / decay_span))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            lr_scale = args.min_learning_rate_ratio + (1.0 - args.min_learning_rate_ratio) * cosine
        current_lr = args.learning_rate * lr_scale
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            val_loss = evaluate(model, validation_examples, device, args.batch_size)
            print(f"step {step:>6} | train loss {accumulated_loss:.4f} | validation loss {val_loss:.4f} | lr {current_lr:.2e}")
            if val_loss < best_loss:
                best_loss = val_loss
                metadata = {
                    "model_state": model.state_dict(), "model_config": config,
                    "step": step, "validation_loss": best_loss, "model_name": "FCT",
                    "model_version": version, "architecture": architecture,
                    "checkpoint_format": 2 if not legacy else 1,
                    "model_full_name": "Froggy Conversation Transformer",
                    "training": "continued-supervised-conversation" if checkpoint is not None
                        else "from-scratch-supervised-conversation",
                    "pretrained_weights": False, "tokenizer": FCT_TOKENIZER,
                    "examples": len(examples),
                    "data_split_seed": args.seed,
                    "validation_ratio": args.validation_ratio,
                    "test_ratio": args.test_ratio,
                }
                if args.init_checkpoint:
                    metadata["initialized_from"] = str(Path(args.init_checkpoint))
                torch.save(metadata, out / "fct-chat.pt")
                (out / "fct-chat-info.json").write_text(
                    json.dumps({key: value for key, value in metadata.items()
                                if key != "model_state"}, indent=2),
                    encoding="utf-8",
                )
    best_checkpoint = torch.load(out / "fct-chat.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state"], strict=True)
    test_loss = evaluate(model, test_examples, device, args.batch_size)
    print(f"Final held-out test loss: {test_loss:.4f}")
    print(f"Best conversational checkpoint saved to {out / 'fct-chat.pt'}")


if __name__ == "__main__":
    main()
