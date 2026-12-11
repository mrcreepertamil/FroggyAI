# FCT 2.0 training plan

FCT 2.0 uses a decoder-only causal Transformer with a 512-byte context. It is trained from random initialization and uses the existing UTF-8 byte tokenizer. The old FCT 1.0 encoder-decoder remains available only for loading and continuing legacy checkpoints.

## Prepare data

Create `model/data/conversations.jsonl`, one JSON object per line with non-empty `prompt` and `response` strings. Include varied, reviewed examples: explanations, follow-ups, clarifying questions, safe coding help, summaries, and appropriate "I don't know" responses. Remove duplicates and keep related examples in the same train/validation split where practical.

Use original writing or datasets whose licenses permit this use. Never include credentials, private conversations, personal records, or sensitive information. A few dozen examples only smoke-test the pipeline. Start with at least 1,000 varied, reviewed examples and grow the dataset based on held-out evaluations.

## Install and run a smoke test

```bash
python -m venv .venv
pip install -r model/requirements.txt
PYTHONPATH=model python -m unittest discover -s model/tests -v
python model/train_chat.py --data model/data/conversations.jsonl --steps 5 --batch-size 2 --block-size 64 --n-embd 32 --n-head 2 --n-layer 1 --eval-interval 1 --out model/experiments/smoke
```

This checks that the training pipeline runs; it does not measure intelligence. For a real initial experiment, use the default 512-byte context and 128-wide, 4-layer model, with more data and training steps.


## Experimental FCT 1.3 comparison

FCT 1.3.1 adds configurable top-k sparse-MoE routing, SwiGLU experts, final RMSNorm, and a load-balancing auxiliary loss. The trainer also supports gradient accumulation, warmup, cosine learning-rate decay, and AdamW weight decay. The design is inspired by general MoE concepts discussed in DeepSeek-V3. It is not a
DeepSeek implementation and does not use DeepSeek weights. Run it separately:

```bash
python model/train_chat.py --architecture fct-1.3-moe --num-experts 4 \
  --data model/data/conversations.jsonl --out model/experiments/fct-1.3 \
  --steps 2000 --batch-size 8 --device auto
```

Keep the FCT 2.0 baseline checkpoint untouched. Use identical data splits,
training budgets, seeds where practical, and generation settings for both
runs. Compare held-out loss and manually inspect a fixed set of questions for
relevance, factuality, coherence, repetition, and instruction following.
The auxiliary routing loss is a training aid, not evidence of better reasoning.
Do not deploy the experimental checkpoint until it passes regression and
quality checks.

## Hardware

- Try the small smoke test on CPU first.
- If full training is too slow or runs out of memory, use a GPU notebook such as Google Colab.
- Do not train on the Render free inference service. Train elsewhere and deploy only the selected checkpoint.
- Record dataset version, device, model configuration, seed, steps, and validation loss.

## Evaluate

Keep a fixed test set outside the training data. Compare validation loss and inspect generated answers for relevance, correctness, coherence, variety, instruction following, and appropriate uncertainty. Lower byte-level loss alone does not prove helpfulness.

## Fine-tuning and compatibility

To continue an existing compatible FCT checkpoint:

```bash
python model/train_chat.py --data model/data/conversations.jsonl --init-checkpoint PATH_TO_CHECKPOINT --out model/experiments/continued --steps 1000 --batch-size 8 --device auto
```

The trainer preserves the checkpoint's architecture. An FCT 1.0 checkpoint continues using the legacy encoder-decoder; it cannot be converted into FCT 2.0 weights. A new v2 run starts from random weights.

## Next milestone: subword tokenizer

The byte tokenizer is deliberately unchanged in this release. A versioned BPE/subword tokenizer should be the next separate upgrade, including tokenizer training, saved vocabulary/merges, encode/decode tests, and checkpoint compatibility checks. Do not change token IDs under an existing checkpoint.


## Multi-turn context and honest evaluation

The supervised trainer accepts either the original prompt/response rows or
multi-turn conversation rows with a conversation_id and a messages array.
Each assistant turn becomes a target conditioned on earlier user and assistant
turns. Splits are grouped by conversation ID into train, validation, and
held-out test sets to avoid leaking turns from one conversation across splits.
The final held-out test loss is reported after selecting the best validation
checkpoint. This improves context supervision and evaluation discipline; it
does not by itself create broad understanding. The current 43-example starter
dataset is far too small for that goal. Build a large, diverse, reviewed,
licensed dataset and evaluate on questions that were never used in training.


## Stage 0: self-supervised language pretraining

Use `model/pretrain.py` on a large UTF-8 corpus to train next-byte prediction
before conversational fine-tuning. It creates non-overlapping train,
validation, and held-out test regions and saves a checkpoint compatible with
`train_chat.py`. Use original or appropriately licensed data only. The
recommended sequence is raw-text pretraining, then supervised multi-turn chat
fine-tuning, then evaluation on a separate fixed test set. This pipeline
provides the missing language-model pretraining stage; it does not guarantee
human-like understanding. Corpus quality, size, model capacity, tokenizer
efficiency, compute, and evaluation all remain limiting factors.


## DeepSeek-inspired multi-token prediction (MTP) experiment

FCT supports an auxiliary future-byte prediction objective. Its main causal
head predicts the next byte, while lightweight parallel heads also predict
bytes two or more positions ahead. This borrows the high-level MTP idea in
DeepSeek-V3, but is not a reproduction of DeepSeek's sequential MTP modules.

Raw-text pretraining enables two auxiliary heads by default. For a scratch
chat-only run, opt in with `--mtp-depth 2`; use `--mtp-depth 0` to disable it.
The configuration is saved in checkpoints and preserved during fine-tuning.
Compare held-out loss and actual generations against an identical baseline.

Example:

```bash
python model/pretrain.py --data model/data/train.txt \
  --architecture fct-1.3-moe --num-experts 4 --mtp-depth 2 \
  --steps 10000 --batch-size 16 \
  --out model/experiments/fct-1.3-mtp-pretrain
```

MTP is a training objective, not a substitute for a large, high-quality,
appropriately licensed text corpus.
