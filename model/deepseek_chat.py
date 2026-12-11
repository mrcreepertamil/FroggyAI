"""DeepSeek-inspired interactive chat shell powered by FCT.

This adapts the interactive conversation-loop pattern from DeepSeek-V3's
inference/generate.py to FCT's byte-token model and prompt format. It does not
load DeepSeek model code or weights.

Run from the repository root:
    python model/deepseek_chat.py --checkpoint model/checkpoints/fct-chat.pt
"""

# Adapted from the interactive chat flow in:
# https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/generate.py
#
# MIT License
# Copyright (c) 2023 DeepSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from froggy_model import FCT_VERSION, model_from_checkpoint
from prompt_format import build_inference_prompt


@dataclass
class ChatMessage:
    role: str
    content: str


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def load_fct(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = model_from_checkpoint(checkpoint).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint.get("model_version", FCT_VERSION)


def generate_reply(
    model,
    messages: list[ChatMessage],
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    prompt = build_inference_prompt(messages, model.block_size)
    input_ids = torch.tensor([list(prompt)], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

    generated = bytes(output[0, input_ids.shape[1]:].tolist())
    reply = generated.decode("utf-8", errors="replace")
    for stop in ("\\nUser:", "\\nFCT:"):
        if stop in reply:
            reply = reply.split(stop, 1)[0]
    return reply.strip()


def run_chat(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.cpu_threads))

    model, version = load_fct(Path(args.checkpoint), device)
    messages: list[ChatMessage] = []
    if args.system:
        messages.append(ChatMessage("system", args.system))

    print(f"FroggyAI interactive chat — FCT {version} ({device})")
    print("Commands: /clear clears conversation, /help shows commands, /exit quits.")

    while True:
        try:
            user_text = input("\\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\\nGoodbye.")
            break

        if not user_text:
            continue
        command = user_text.lower()
        if command in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if command == "/clear":
            messages = [m for m in messages if m.role == "system"]
            print("Conversation cleared.")
            continue
        if command == "/help":
            print("/clear — clear conversation history")
            print("/exit  — quit")
            print("/help  — show commands")
            continue

        messages.append(ChatMessage("user", user_text))
        try:
            reply = generate_reply(
                model,
                messages,
                device,
                args.max_new_tokens,
                args.temperature,
                args.top_k,
            )
        except Exception as exc:
            messages.pop()
            print(f"FCT generation failed: {type(exc).__name__}: {exc}")
            continue

        if not reply:
            reply = "(FCT returned an empty response.)"
        print(f"FCT: {reply}")
        messages.append(ChatMessage("assistant", reply))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive FCT chatbot using a DeepSeek-inspired chat loop."
    )
    parser.add_argument(
        "--checkpoint",
        default="model/checkpoints/fct-chat.pt",
        help="Path to an existing FCT checkpoint.",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument(
        "--system",
        default="You are FCT, the FroggyAI assistant. Be helpful, clear, and honest.",
        help="Optional system instruction included in the conversation context.",
    )
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least 1")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if not 0 < args.temperature <= 2:
        parser.error("--temperature must be greater than 0 and at most 2")
    if args.top_k < 0:
        parser.error("--top-k cannot be negative")
    return args


if __name__ == "__main__":
    run_chat(parse_args())
