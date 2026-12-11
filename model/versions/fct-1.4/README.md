# FCT 1.4 — experimental generation

FCT 1.4 is a new, independently initialized model generation. It lives beside
FCT 1.0, 1.3 and 2.0; it does not replace or convert their code or checkpoints.

## Architecture

- Decoder-only causal Transformer.
- ByteLevel BPE tokenizer, saved as `tokenizer.json` beside the experiment.
- Grouped-query attention (GQA), rotary position embeddings (RoPE).
- RMSNorm before attention and feed-forward blocks.
- SwiGLU feed-forward networks.
- Tied token embedding and language-model output weights.
- PyTorch scaled-dot-product attention.

Initial defaults are intentionally modest and configurable: 256 hidden width,
6 layers, 8 query heads, 2 KV heads, 768 SwiGLU width, and 1,024-token context.
These are starting settings, not claims of superior quality.

## Install

From the repository root:

```bash
pip install -r model/versions/fct-1.4/requirements.txt
```

## Prepare data and pretrain

Use a UTF-8 text corpus that you own or are licensed to use. The tokenizer is
trained on the corpus and saved with the experiment. The script keeps a
chronological train/validation/test split and saves the best validation
checkpoint only in the version-specific experiment directory.

```bash
python model/versions/fct-1.4/pretrain.py \
  --data path/to/your/licensed-corpus.txt \
  --out model/experiments/fct-1.4 \
  --steps 10000 --device auto
```

For subsequent runs with the same tokenizer, pass
`--tokenizer model/experiments/fct-1.4/tokenizer.json`.

## Compatibility and status

FCT 1.4 uses a different tokenizer and parameter layout. Its checkpoints are
not compatible with FCT 1.3 or 2.0. Do not point the production inference
service at these candidate checkpoints until a separate loader, evaluation,
and explicit deployment decision exist.

No training is performed by adding this code. The model starts with random
weights. A small corpus will overfit and will not produce a capable assistant.
Build a large, diverse, rights-cleared corpus and evaluate on held-out tasks,
including code and Minecraft modding, before considering fine-tuning or release.

DeepSeek publications can inform design choices, but this implementation is
written independently; it does not copy DeepSeek source code or use its weights.
Review upstream licences before reusing any external implementation.
