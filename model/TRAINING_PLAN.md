# FCT training plan: scratch vs checkpoint fine-tuning

This guide compares two honest training paths for FroggyAI's own FCT model. Both runs must use the same conversation file, the same held-out split, and the same model configuration. Do not deploy either checkpoint until it passes the evaluation checklist.

## What the two experiments mean

- **Scratch baseline:** initialize FCT with random weights, then train on the conversation dataset.
- **Checkpoint fine-tuning:** initialize FCT from an existing compatible FCT checkpoint, then train on the exact same dataset. The trainer creates a fresh optimizer; this is weight fine-tuning, not restoration of the previous optimizer state.

The current trainer supports `--init-checkpoint`. It reads the saved model configuration and refuses incompatible architecture overrides. The current tokenizer remains UTF-8 byte-level (256 IDs), so this experiment does not change tokenizer or tensor shapes.

## Before training

1. Use a local computer or a trusted hosted notebook with enough RAM/storage. Do not train on the free Render inference service; it has very limited CPU and memory and should serve requests, not run training.
2. Install dependencies from the repository root:
   ```bash
   python -m venv .venv
   # Activate .venv, then:
   pip install -r model/requirements.txt
   ```
3. Create `model/data/conversations.jsonl`. Each line must be one JSON object with non-empty `prompt` and `response` strings. Use original writing or datasets whose licenses explicitly permit this use. Do not put private chats, credentials, personal records, or sensitive information in the dataset.
4. Build a varied dataset: greetings, follow-up questions, explanations, clarification requests, safe coding examples, summaries, and cases where the correct answer is "I don't know." Avoid hundreds of near-identical greeting examples.
5. Remove duplicate and near-duplicate examples. Keep related paraphrases and examples from the same source in the same split where practical, so validation is not just a copy of training material.

A few dozen examples are only enough to verify that the pipeline runs. They are not enough to teach a general chat model. Aim for at least 1,000 varied, reviewed examples for an initial experiment, then expand substantially based on evaluation. Quality and coverage matter more than raw count.

## Experiment 1: inspect the old checkpoint

If you have the existing checkpoint file locally:

```bash
python -c "import torch; c=torch.load('PATH_TO_OLD_CHECKPOINT', map_location='cpu', weights_only=True); print(c.get('model_config')); print(c.get('tokenizer', 'legacy/unspecified'))"
```

Keep a backup. Never overwrite the only copy of the old checkpoint.

If you do not have the checkpoint file locally, run the scratch experiment first. The checkpoint used by the hosted service is stored separately and is not automatically available in this repository.

## Experiment 2: train the scratch baseline

For a fair comparison, use the exact architecture printed in Experiment 1. Replace the dimension placeholders below with its saved values. If there is no old checkpoint, use the trainer defaults (block size 128, embedding 128, 4 heads, 4 layers).

```bash
python model/train_chat.py \
  --data model/data/conversations.jsonl \
  --out model/experiments/scratch \
  --steps 3000 \
  --batch-size 8 \
  --learning-rate 0.0002 \
  --seed 1337 \
  --device auto
```

For a non-default old architecture, add matching `--block-size`, `--n-embd`, `--n-head`, and `--n-layer` arguments.

## Experiment 3: fine-tune the existing checkpoint

Use the same data file and seed. The trainer automatically reads the checkpoint architecture.

```bash
python model/train_chat.py \
  --data model/data/conversations.jsonl \
  --init-checkpoint PATH_TO_OLD_CHECKPOINT \
  --out model/experiments/finetuned \
  --steps 1000 \
  --batch-size 8 \
  --learning-rate 0.00005 \
  --seed 1337 \
  --device auto
```

The lower learning rate is a cautious starting point for fine-tuning. If validation loss rises or outputs become more repetitive, stop rather than increasing training blindly.

## Compare results

Both output folders contain `fct-chat.pt` and `fct-chat-info.json`. Compare:

1. Validation loss on the same held-out examples.
2. Responses to a fixed test set that was not included in training.
3. Whether replies are relevant, grammatical, varied, and appropriately cautious.
4. Whether the model follows the prompt instead of repeating it or producing unrelated text.
5. Whether it can answer paraphrased questions, not just memorize exact training wording.

Lower validation loss is useful, but it does not prove good conversation quality. Byte-level loss is not a direct measure of helpfulness. Keep a small fixed test set outside the training JSONL and evaluate it manually after every experiment.

## Hardware guidance when you are unsure

- First run a tiny smoke test on CPU: 5–10 steps, small batch, and a small model configuration. This checks the pipeline, not quality.
- If CPU training is too slow, use a GPU notebook such as Google Colab. Keep a copy of the dataset and checkpoint in storage you control.
- Do not put training workloads on the Render free inference instance. Train elsewhere, then upload only the selected checkpoint through a secure deployment process.
- Record the device, configuration, dataset version, seed, steps, and validation loss for every run.

## Important limitations and next stage

This first comparison deliberately keeps the architecture and byte tokenizer fixed. The current 128-byte context is very short, and byte tokens use context inefficiently. After we have a reliable dataset and evaluation set, a separate FCT architecture experiment can compare a subword tokenizer and a longer context window. That requires training a new model from scratch; it cannot directly reuse the existing byte-token checkpoint.

Do not label a checkpoint "better" based only on training loss. Do not replace the live checkpoint until the candidate passes tests and you have preserved a rollback copy.
