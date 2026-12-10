# FCT 2.0 — Froggy Conversation Transformer

**FCT 2.0.0** introduces a decoder-only causal Transformer architecture. It remains an original PyTorch model initialized from random weights; it does not load GPT, LLaMA, BERT, or other pretrained model weights and does not call an external AI model API.

> **Important:** FCT 2.0 is an architecture and training-pipeline upgrade, not a claim that the model is already a capable general-purpose assistant. It needs a much larger, carefully reviewed dataset and substantial training/evaluation before its responses become reliable.

## What changed in 2.0

- Replaced the encoder-decoder stack with a standard decoder-only causal Transformer.
- Increased the default context window from 128 to **512 UTF-8 bytes**.
- Kept the existing 256-ID UTF-8 byte tokenizer so the data pipeline remains usable.
- Retained FCT 1.0 model loading through a legacy compatibility class. Old weights are not silently converted into v2 weights.
- Updated scratch and conversational training defaults to FCT 2.0.
- Preserved response-only supervised loss for prompt/response training.

## Architecture

| Setting | FCT 2.0 default |
|---|---:|
| Architecture | Decoder-only causal Transformer |
| Vocabulary | 256 UTF-8 byte IDs |
| Context | 512 bytes |
| Embedding width | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Feed-forward width | 512 |
| Dropout | 0.1 |
| Initialization | Random weights |
| Framework | PyTorch |

The tokenizer is still byte-level: a visible character may use multiple tokens. The next tokenizer milestone should be a versioned subword tokenizer (for example, BPE) with its vocabulary stored alongside each checkpoint. That change is intentionally separate because tokenizer changes make old checkpoints incompatible.

## Install and test

Python 3.10+, PyTorch 2.2+:

```bash
python -m venv .venv
pip install -r model/requirements.txt
PYTHONPATH=model python -m unittest discover -s model/tests -v
```

Passing tests checks software behaviour, not answer quality.

## Train from scratch

Prepare reviewed, varied prompt/response examples in `model/data/conversations.jsonl`:

```json
{"prompt":"User: Hi!\\nFCT:","response":"Hello! How can I help?"}
{"prompt":"User: What is a Transformer?\\nFCT:","response":"A Transformer is a neural network architecture that uses attention to process sequences."}
```

Then run:

```bash
python model/train_chat.py --data model/data/conversations.jsonl --steps 2000 --batch-size 8 --device auto
```

The best validation checkpoint is saved to `model/checkpoints/fct-chat.pt`. The raw-text trainer is also available:

```bash
python model/train.py --data model/data/train.txt --steps 3000 --device auto
```

Use original or appropriately licensed data. Do not include private conversations, credentials, personal records, or sensitive information. A few dozen examples only test the pipeline; they do not teach general conversation. Begin with at least 1,000 varied, reviewed examples, then expand based on held-out evaluation.


## FCT 1.3 experimental sparse-MoE mode

FCT 1.3 is an optional experiment built on the existing FCT 2.0 decoder-only
Transformer. It adds a small top-1 sparse Mixture-of-Experts (MoE) adapter:
each token is routed to one of several compact feed-forward experts, and a
small load-balancing auxiliary loss discourages the router from sending every
token to the same expert.

This is an independent, lightweight adaptation of the general MoE idea
described in DeepSeek-V3. The official source repositories used as reading
references are [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) and
[DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1). It does **not** copy DeepSeek source code, import
DeepSeek weights, reproduce DeepSeek's full architecture, or require DeepSeek
at inference time. The official DeepSeek-V3 repository describes a 671B-total,
37B-activated-parameter model; that scale is not appropriate for FCT's current
hardware. The code repository is MIT-licensed, while its model weights have a
separate model licence; check the relevant licence before reusing any code or
weights.

### Train an FCT 1.3 candidate

Use the same reviewed JSONL data format, but save the candidate to a separate
directory so the current checkpoint is not overwritten:

```bash
python model/train_chat.py \
  --architecture fct-1.3-moe \
  --num-experts 4 \
  --data model/data/conversations.jsonl \
  --out model/experiments/fct-1.3 \
  --steps 2000 \
  --batch-size 8 \
  --device auto
```

The default FCT 2.0 trainer remains unchanged when `--architecture` is not
specified. Fine-tuning an existing checkpoint preserves its saved architecture;
the trainer will not silently convert FCT 2.0 or legacy FCT 1.0 weights into
FCT 1.3. The new checkpoint records architecture
`decoder-only-causal-transformer-v2-sparse-moe` and model version `1.3.0`.

FCT 1.3 is experimental. More experts do not automatically mean better answers.
Compare it with FCT 2.0 using the same training data, held-out evaluation set,
training budget, and generation settings. Inspect answer quality and routing
behaviour before considering any production use.

## FCT 1.0 checkpoint compatibility

The inference service and local generator automatically detect FCT 1.0 encoder-decoder checkpoints and load them with the legacy model class. They also load FCT 2.0 decoder-only checkpoints. FCT 1.0 weights cannot be directly fine-tuned into the different v2 architecture; use a fresh v2 training run for the new model. To continue training an old checkpoint, the trainer preserves its legacy architecture.

## Training and deployment

See [TRAINING_PLAN.md](TRAINING_PLAN.md) for dataset preparation, hardware guidance, and evaluation. See [LLAMA_TEACHER_AND_SPEED.md](LLAMA_TEACHER_AND_SPEED.md) for the optional Meta Llama teacher workflow and inference speed controls. Train locally or in a GPU notebook; do not train on the Render free inference service. Keep the current production checkpoint as a rollback copy. Only replace it after the candidate has passed tests and fixed held-out quality checks.

## Limitations

- The model is still small and has no pretrained language knowledge. The optional Meta Llama teacher creates reviewable training drafts; it does not transfer Llama weights or run in production chat.
- The tokenizer remains byte-level and the 512-byte context is still short compared with modern language models.
- It may produce repetitive, nonsensical, or incorrect text.
- It has no built-in factual database, web access, or automatic learning from live chats.
- A larger architecture alone does not create intelligence; data quality, training compute, evaluation, and iteration are essential.
