# FroggyGPT — original model experiment 🐸

FroggyGPT is FroggyAI's first language-model experiment. It is a small decoder-only
Transformer initialized with random weights and trained from scratch. It does
not load Llama, GPT, or any other pretrained model.

## What this is

- A causal Transformer language model implemented in PyTorch.
- A byte-level tokenizer (UTF-8 bytes, IDs 0–255).
- A training script that learns next-token prediction from a text file.
- A text-generation script for a saved checkpoint.

This is an educational prototype, not a ChatGPT-scale model. It will initially
produce weak, repetitive output. Model quality depends heavily on dataset size,
quality, training time, and compute.

## Requirements

- Python 3.10 or newer.
- PyTorch 2.2 or newer.
- A computer with CPU support. A compatible GPU makes training faster but is
  not required for the tiny starter configuration.
- A UTF-8 text corpus that you have permission to use.

## 1. Install

From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install:

```bash
pip install -r model/requirements.txt
```

## 2. Prepare data

Create `model/data/train.txt`. Start with original text that you wrote and
have permission to use. See [data/README.md](data/README.md).

The trainer uses the first 90% of the bytes for training and the last 10% for
validation. Keep related passages together if you want a meaningful validation
split.

## 3. Train from scratch

Run from the repository root:

```bash
python model/train.py --data model/data/train.txt --steps 3000
```

The model starts with randomly initialized weights. The best validation
checkpoint is saved to `model/checkpoints/froggy-gpt.pt`.

For a smaller CPU test:

```bash
python model/train.py --data model/data/train.txt --steps 100 --batch-size 4 --block-size 64 --n-embd 64 --n-head 4 --n-layer 2 --device cpu
```

## 4. Generate text

```bash
python model/generate.py --prompt "FroggyAI: "
```

## Architecture

The initial configuration is deliberately small:

- Vocabulary: 256 UTF-8 byte values.
- Context length: 128 tokens by default.
- Embedding width: 128.
- Transformer blocks: 4.
- Attention heads: 4.
- Objective: predict the next byte at every position.

The trainer saves the exact architecture configuration with each checkpoint.

## Cloud deployment status

The training code runs outside Cloudflare. Cloudflare Workers AI is an inference
platform; Cloudflare states that it does not provide GPU access for customers
to train large language models. Running this custom PyTorch checkpoint behind
the FroggyAI website will require a separate inference host or a compatible
custom-model deployment path. The current website still uses its existing
Workers AI model until that integration is implemented.

## Roadmap

1. Train and test this tiny model locally.
2. Improve the dataset and tokenizer.
3. Scale the architecture and training process carefully.
4. Evaluate outputs on a held-out set.
5. Build a chat-format training dataset and instruction-tuning stage.
6. Host the trained model and connect it to the FroggyAI API.
