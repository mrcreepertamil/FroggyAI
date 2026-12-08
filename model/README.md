# FCT — Froggy Conversation Transformer 🐸

**FCT** is FroggyAI's standalone, original encoder-decoder Transformer language
model. Both its encoder and decoder are initialized with random weights and
trained from scratch. It does not load, call, or depend on GPT, Llama, BERT,
or any other pretrained or external AI model. The model runs using its own
PyTorch implementation and its own trained checkpoint.

## What FCT contains

- A Transformer **encoder** that builds contextual representations of the input.
- A Transformer **decoder** that generates output using causal self-attention
  and cross-attention to the encoder.
- Causal masks on the encoder, decoder, and cross-attention to prevent future
  bytes from leaking into next-byte predictions.
- A standalone PyTorch implementation; no external model API or pretrained
  model weights are used.
- A byte-level tokenizer (UTF-8 bytes, IDs 0–255).
- A training script that learns next-token prediction from a text file.
- A generation script that samples text from a saved FCT checkpoint.
- Checkpoint metadata recording the model name, architecture, tokenizer, and
  training status.

The current implementation is an educational prototype, not a ChatGPT-scale
assistant. Before meaningful training, its output will be weak and repetitive.
Quality depends on the size and quality of the permitted training corpus,
training time, architecture, and compute.

## Requirements

- Python 3.10 or newer.
- PyTorch 2.2 or newer.
- CPU support; a compatible GPU can make training faster.
- UTF-8 text that you have permission to use.

## 1. Install

From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install:

```bash
pip install -r model/requirements.txt
```

## 2. Prepare training data

Create `model/data/train.txt`. Begin with original text you wrote or text
whose license permits this use. See [data/README.md](data/README.md).
Do not put passwords, private conversations, personal records, or other
sensitive information into the training corpus.

The trainer uses the first 90% of bytes for training and the last 10% for
validation. This is a simple starter split, not a sophisticated dataset
curation pipeline.

## 3. Train FCT from scratch

Run from the repository root:

```bash
python model/train.py --data model/data/train.txt --steps 3000
```

FCT starts with randomly initialized weights. The best validation checkpoint
is saved to `model/checkpoints/fct.pt`, with metadata in
`model/checkpoints/model-info.json`.

For a small CPU smoke-test run:

```bash
python model/train.py --data model/data/train.txt --steps 100 --batch-size 4 --block-size 64 --n-embd 64 --n-head 4 --n-layer 2 --device cpu
```

## 4. Teach FCT to answer conversations

Create `model/data/conversations.jsonl` with one JSON object per line. Each object has a `prompt` and a target `response`:

```json
{"prompt":"User: Hi!\\nFCT:","response":"Hello! How can I help?"}
{"prompt":"User: What is a Transformer?\\nFCT:","response":"A Transformer is a neural network architecture that uses attention to process sequences."}
```

Train from random initialization on those examples:

```bash
python model/train_chat.py --data model/data/conversations.jsonl --steps 2000
```

The trainer masks prompt tokens from the loss and learns to predict response
bytes given the prompt. It prints training and validation loss and saves the
best conversational checkpoint as `model/checkpoints/fct-chat.pt`. Add varied,
accurate examples you have permission to use. Do not include passwords,
private chats, or personal records. A tiny dataset can lead to memorization,
so this is a first learning experiment rather than proof of a capable chatbot.

## 5. Generate text

```bash
python model/generate.py --prompt "User: Hello\nFCT: "
```

FCT must be trained first. The greeting shortcuts in `greetings.py` are
simple application logic; they are not proof that the neural model learned
those responses.

## Initial architecture

- Vocabulary: 256 UTF-8 byte values.
- Context length: 128 tokens by default.
- Embedding width: 128.
- Encoder layers: 4 by default.
- Decoder layers: 4 by default.
- Attention heads per layer: 4.
- Objective: predict the next byte at every position through the decoder.
- Initialization: random; no pretrained weights.

The encoder and decoder use the same byte and position embedding table in
this starter version. The encoder-decoder stack is trained jointly from
random initialization. This small configuration is a starting point for
experimentation, not a claim of production readiness or broad language ability.

**Checkpoint compatibility:** this architecture changes the model parameter
layout. Any checkpoint created by the previous decoder-only prototype is
incompatible and must be retrained with the updated scripts.

## Cloud and website integration

FroggyAI's Worker chat route has been changed to call the FCT inference API
instead of Llama or Workers AI. The integration service is in [SERVE.md](SERVE.md).

This is integration code, not a completed live cutover: FCT still needs a
trained checkpoint, the inference service must be hosted at a reachable HTTPS
address, and the Worker needs `FCT_API_URL` plus `FCT_API_TOKEN`. Until those
steps are complete, chat will report that FCT is not connected rather than
silently using another model.

The website, login, and D1 memory remain. File analysis is temporarily
disabled because the prototype's 128-byte context window is too short to
analyze uploaded files reliably.

## Roadmap

1. Prepare a small, permission-cleared training corpus.
2. Run a CPU smoke test and fix any issues found.
3. Train the starter model and inspect validation loss and generated samples.
4. Improve tokenizer, dataset quality, and conversational formatting.
5. Add instruction tuning and systematic evaluation.
6. Host FCT inference and integrate it with the FroggyAI API when it is ready.
