"""Generate text using a locally trained FCT checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from froggy_model import FCT, FCT_VERSION, model_from_checkpoint
from greetings import get_greeting, get_how_are_you_reply, is_greeting, is_how_are_you


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with FCT 2.0.")
    parser.add_argument("--version", action="version", version=f"FCT {FCT_VERSION}")
    parser.add_argument("--checkpoint", default="model/checkpoints/fct.pt")
    parser.add_argument("--prompt", default="User: Hello\nFCT: ")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()

    # These are deterministic application-level greeting shortcuts, not learned
    # model capabilities. FCT itself learns from its training corpus.
    if is_how_are_you(args.prompt):
        print(get_how_are_you_reply())
        return
    if is_greeting(args.prompt):
        print(get_greeting())
        return

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("CUDA was requested but is not available.")
        if args.device == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise SystemExit("MPS was requested but is not available.")

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise SystemExit(
            f"FCT checkpoint not found: {checkpoint_path}. Train FCT first with model/train.py."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    prompt_bytes = args.prompt.encode("utf-8")
    if not prompt_bytes:
        prompt_bytes = b" "
    input_ids = torch.tensor([list(prompt_bytes)], dtype=torch.long, device=device)
    output = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    generated = bytes(output[0].tolist())
    print(generated.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
