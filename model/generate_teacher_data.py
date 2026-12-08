"""Create human-reviewable FCT training examples using Meta Llama locally.

Install optional dependencies from model/teacher-requirements.txt. For gated
Meta Llama checkpoints, accept Meta's model licence on Hugging Face and set
HF_TOKEN in your local environment. This script never sends FCT user chats to
the teacher; it creates drafts from the built-in topic list.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

TOPICS = [
    "basic greetings and introductions",
    "explaining Python variables and data types",
    "debugging a simple Python error",
    "explaining loops and conditional statements",
    "explaining HTML, CSS, and JavaScript basics",
    "explaining Git commits and branches",
    "explaining how a neural network learns",
    "explaining the Transformer attention mechanism",
    "safe internet and password practices",
    "helping plan a small programming project",
    "explaining a science concept for a beginner",
    "summarizing a short technical idea clearly",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Draft FCT examples with a local Meta Llama model.")
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", default="model/data/teacher_drafts.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def choose_device(torch, name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable.")
    if name == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise SystemExit("MPS requested but unavailable.")
    return torch.device(name)


def extract_example(text):
    """Parse one JSON object from the teacher output; reject malformed drafts."""
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        item = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    prompt, response = item.get("prompt"), item.get("response")
    if not isinstance(prompt, str) or not isinstance(response, str):
        return None
    prompt, response = prompt.strip(), response.strip()
    if not prompt or not response:
        return None
    if len(prompt) > 3000 or len(response) > 3000:
        return None
    return {"prompt": prompt, "response": response}


def main():
    args = parse_args()
    if args.count < 1 or args.max_new_tokens < 32:
        raise SystemExit("--count must be positive and --max-new-tokens at least 32.")
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Teacher dependencies are missing. Run: pip install -r model/teacher-requirements.txt"
        ) from exc

    random.seed(args.seed)
    device = choose_device(torch, args.device)
    token = os.getenv("HF_TOKEN")
    print(f"Loading teacher model {args.model} on {device} ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, token=token)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.model, token=token, torch_dtype=dtype
        ).to(device)
    except Exception as exc:
        raise SystemExit(
            "Could not load the teacher model. Check model access/licence acceptance, "
            "HF_TOKEN if required, available RAM/VRAM, and the model ID. "
            f"Details: {type(exc).__name__}: {exc}"
        ) from exc
    model.eval()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                existing.add((row.get("prompt"), row.get("response")))
            except json.JSONDecodeError:
                continue

    written = 0
    attempts = 0
    max_attempts = args.count * 3
    with output.open("a", encoding="utf-8") as handle:
        while written < args.count and attempts < max_attempts:
            attempts += 1
            topic = random.choice(TOPICS)
            variation = random.choice([
                "beginner explanation", "short practical example",
                "step-by-step answer", "common mistake and correction",
            ])
            user_prompt = (
                f"Create one original training example about {topic}, in the style of a "
                f"helpful general-purpose programming and learning assistant. Focus: {variation}. "
                "Return ONLY a JSON object with exactly two string fields: "
                '"prompt" (a realistic user message) and "response" (a correct, concise answer). '
                "Do not include markdown fences or extra commentary."
            )
            messages = [
                {"role": "system", "content": "You are a careful assistant-data author. Be accurate, safe, clear, and concise. Do not invent facts."},
                {"role": "user", "content": user_prompt},
            ]
            if hasattr(tokenizer, "apply_chat_template"):
                input_ids = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, return_tensors="pt"
                ).to(device)
            else:
                rendered = "System: " + messages[0]["content"] + "\nUser: " + user_prompt + "\nAssistant:"
                input_ids = tokenizer(rendered, return_tensors="pt").input_ids.to(device)
            with torch.inference_mode():
                generated = model.generate(
                    input_ids,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            answer = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)
            example = extract_example(answer)
            if example is None or (example["prompt"], example["response"]) in existing:
                continue
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")
            handle.flush()
            existing.add((example["prompt"], example["response"]))
            written += 1
            print(f"Drafted {written}/{args.count}")

    print(f"Saved {written} new drafts to {output}.")
    print("IMPORTANT: These are unverified teacher-generated drafts. Review facts, safety, originality, and quality before using them for FCT training.")


if __name__ == "__main__":
    main()
