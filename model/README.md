# FCT 1.0 — Froggy Conversation Transformer 🐸

**FCT 1.0.0** is the first versioned release of FroggyAI's original language-model engine. It is an independently implemented, byte-level encoder-decoder Transformer written in PyTorch. It starts with randomly initialized weights and learns only from the dataset used by its training scripts. It does not load pretrained GPT, LLaMA, BERT, or other model weights, and it does not call an external AI model API.

> **Release status:** The model engine, training scripts, inference API, and regression tests are versioned as 1.0.0. This does not mean a capable, generally useful 1.0 trained checkpoint is included. The existing small experimental checkpoint predates the versioned release and is labelled as a legacy checkpoint by the inference service.

## Release identity

| Field | Value |
|---|---|
| Name | FCT |
| Full name | Froggy Conversation Transformer |
| Release | 1.0.0 |
| Architecture | Causal encoder-decoder Transformer |
| Tokenizer | UTF-8 byte-level, 256 token IDs |
| Initialization | Random weights |
| Framework | PyTorch |
| Training objective | Next-byte prediction |
| External pretrained model | None |

## What is included

- A standalone Transformer encoder and decoder, with causal self-attention and causal cross-attention.
- Shared byte-token and position embeddings.
- A next-byte prediction head with tied token-embedding weights.
- Scratch-training scripts for raw text and prompt/response examples.
- Best-validation-loss checkpoint saving and JSON metadata.
- A token-authenticated FastAPI inference service.
- Model regression tests for tensor shapes, finite loss, gradients, generation, checkpoint loading, and causal masking.
- Release/version reporting through the inference service health endpoint.

## Requirements

- Python 3.10 or newer.
- PyTorch 2.2 or newer.
- CPU supported; compatible GPU acceleration is optional.
- Training text you wrote or are licensed to use.

## Install

From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then:

```bash
pip install -r model/requirements.txt
```

## Run the regression tests

From the repository root:

```bash
PYTHONPATH=model python -m unittest discover -s model/tests -v
```

These tests validate core software behaviour. Passing them does not measure conversational intelligence or factual accuracy.

## Compare training approaches

See [TRAINING_PLAN.md](TRAINING_PLAN.md) for a step-by-step comparison of training FCT from scratch versus fine-tuning an existing compatible checkpoint. The conversational trainer accepts `--init-checkpoint PATH`; without that option it starts from random weights. Both experiments should use the same reviewed dataset and held-out examples. Keep the old checkpoint as a backup and do not train on the Render inference service.

## Prepare training data

### Raw text

Create `model/data/train.txt` with original or appropriately licensed text. See [data/README.md](data/README.md). Avoid passwords, private conversations, personal records, or other sensitive information.

Train:

```bash
python model/train.py --data model/data/train.txt --steps 3000
```

The best checkpoint is saved to `model/checkpoints/fct.pt`.

### Prompt/response examples

Create `model/data/conversations.jsonl`, one JSON object per line:

```json
{"prompt":"User: Hi!\\nFCT:","response":"Hello! How can I help?"}
{"prompt":"User: What is a Transformer?\\nFCT:","response":"A Transformer is a neural network architecture that uses attention to process sequences."}
```

Train from random initialization:

```bash
python model/train_chat.py --data model/data/conversations.jsonl --steps 2000
```

The best checkpoint is saved to `model/checkpoints/fct-chat.pt`. Training examples must be accurate, varied, and permitted for this use. A very small dataset can cause memorization and poor generalization.

## Generate text

```bash
python model/generate.py --checkpoint model/checkpoints/fct-chat.pt --prompt "User: Hello!\\nFCT: "
```

## Model configuration

Default training configuration:

- Vocabulary: 256 UTF-8 byte IDs.
- Context length: 128 bytes.
- Embedding width: 128.
- Encoder layers: 4.
- Decoder layers: 4.
- Attention heads: 4.
- Dropout: 0.1.

These are modest experimental settings, not a claim of production-scale capability. The byte tokenizer can split a visible character into multiple tokens, so the context window is short in terms of readable text.

## Checkpoints and compatibility

Training scripts write `model_version`, `architecture`, `checkpoint_format`, tokenizer, model configuration, training step, and validation loss into new checkpoints and their JSON metadata. The 1.0 code changes do not alter the parameter tensor layout, so earlier experimental weights with the same architecture may still load. Checkpoints without version metadata are reported as legacy; they should not be represented as a trained FCT 1.0 release checkpoint.

Do not commit private datasets, API tokens, or private user conversations into the repository.

## Inference service

See [SERVE.md](SERVE.md) for local hosting and Cloudflare connection instructions. The service exposes:

- `GET /health` — service status, release version, and loaded checkpoint version.
- `POST /generate` — token-authenticated text generation.

The Worker integration is separate from this model release. A deployed website does not automatically mean the FCT inference service is hosted or connected.

## Known limitations

- The model is small and its current training corpus is tiny.
- It may produce repetitive, nonsensical, or incorrect text.
- The default context window is only 128 bytes.
- It has no built-in factual knowledge database or automatic web access.
- It does not automatically learn from live user chats.
- A passing software test suite does not establish good language-model quality.
- A meaningful assistant requires a substantially larger, carefully licensed dataset, more training compute, held-out evaluations, and iterative improvements.

**FCT 1.0 is the first versioned foundation—not a claim that the model is already a ChatGPT-level assistant.**
