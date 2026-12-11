"""Small, reproducible next-token pretraining entry point for FCT 1.4.

Use only a UTF-8 corpus you own or are licensed to use. This script writes
candidate checkpoints under the version-specific experiments directory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
import torch
from model import FCT14
from tokenizer import load_tokenizer, train_tokenizer


def args_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="UTF-8 training corpus")
    p.add_argument("--out", default="model/experiments/fct-1.4")
    p.add_argument("--tokenizer", default=None, help="Existing FCT 1.4 tokenizer JSON; trained if omitted")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--block-size", type=int, default=1024)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=768)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def get_device(name):
    if name == "auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()): raise RuntimeError("MPS unavailable")
    return torch.device(name)


def main():
    a = args_parser()
    if min(a.steps, a.batch_size, a.eval_interval, a.block_size) < 1:
        raise SystemExit("steps, batch size, eval interval and block size must be positive")
    random.seed(a.seed); torch.manual_seed(a.seed)
    source = Path(a.data)
    raw = source.read_bytes()
    raw.decode("utf-8")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tokenizer_path = Path(a.tokenizer) if a.tokenizer else out / "tokenizer.json"
    tokenizer = load_tokenizer(str(tokenizer_path)) if a.tokenizer else train_tokenizer(str(source), str(tokenizer_path), a.vocab_size)
    ids = tokenizer.encode(raw.decode("utf-8")).ids
    if len(ids) < 3 * (a.block_size + 1):
        raise SystemExit("Corpus is too small for separate train/validation/test splits at this context length.")
    n_val = max(a.block_size + 1, int(len(ids) * 0.05))
    n_test = max(a.block_size + 1, int(len(ids) * 0.05))
    train_ids = ids[:-n_val-n_test]
    val_ids = ids[-n_val-n_test:-n_test]
    test_ids = ids[-n_test:]
    if min(len(train_ids), len(val_ids), len(test_ids)) <= a.block_size + 1:
        raise SystemExit("Each data split must contain more than block_size + 1 tokens.")
    train = torch.tensor(train_ids, dtype=torch.long)
    val = torch.tensor(val_ids, dtype=torch.long)
    test = torch.tensor(test_ids, dtype=torch.long)
    device = get_device(a.device)
    model = FCT14(tokenizer.get_vocab_size(), a.block_size, a.dim, a.layers, a.heads, a.kv_heads, a.hidden_dim, a.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.learning_rate, weight_decay=0.1)

    def batch(data):
        starts = torch.randint(0, len(data)-a.block_size-1, (a.batch_size,))
        x = torch.stack([data[int(s):int(s)+a.block_size] for s in starts]).to(device)
        y = torch.stack([data[int(s)+1:int(s)+a.block_size+1] for s in starts]).to(device)
        return x, y

    @torch.no_grad()
    def evaluate(data, count=20):
        model.eval()
        losses = [model(*batch(data))[1].item() for _ in range(count)]
        model.train()
        return sum(losses)/len(losses)

    config = model.config
    best = math.inf
    for step in range(1, a.steps + 1):
        model.train()
        x, y = batch(train)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % a.eval_interval == 0 or step == a.steps:
            val_loss = evaluate(val)
            print(f"step {step}/{a.steps} train={loss.item():.4f} val={val_loss:.4f}")
            if val_loss < best:
                best = val_loss
                torch.save({
                    "model_state": model.state_dict(), "model_config": config,
                    "architecture": FCT14.architecture, "model_version": "1.4.0",
                    "tokenizer": "bpe-bytelevel-v1", "tokenizer_path": str(tokenizer_path),
                    "tokenizer_vocab_size": tokenizer.get_vocab_size(),
                    "step": step, "validation_loss": best,
                    "corpus_sha256": hashlib.sha256(raw).hexdigest(),
                    "corpus_bytes": len(raw), "seed": a.seed,
                }, out / "fct-1.4-pretrain.pt")
    checkpoint = torch.load(out / "fct-1.4-pretrain.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_loss = evaluate(test)
    print(f"held-out test loss={test_loss:.4f}")
    (out / "training-summary.json").write_text(json.dumps({
        "version": "1.4.0", "architecture": FCT14.architecture,
        "best_validation_loss": best, "test_loss": test_loss,
        "checkpoint": "fct-1.4-pretrain.pt", "tokenizer": str(tokenizer_path)
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
