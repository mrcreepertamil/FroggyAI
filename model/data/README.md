# FCT training data

Put your UTF-8 plain-text training corpus in this folder as `train.txt`.
That file is intentionally not included: FroggyAI should be trained on a
dataset that its creator has permission to use.

## Good starter data

For the first experiment, create a small, clean text corpus containing
original writing that you made yourself. Separate examples with blank lines.
You can include short explanations, question/answer examples, and programming
notes that you wrote.

Before using any dataset, check its license and usage terms. Do not include
private conversations, passwords, personal records, or information you do
not have permission to use.

## Important

This starter model uses a byte-level tokenizer: every UTF-8 byte is a token.
It has a vocabulary of 256 tokens and does not need a separate tokenizer file.
The tiny starter model is mainly for learning the training process. A small
dataset will produce repetitive and unreliable text; it will not behave like
a modern general-purpose assistant.

## Conversational examples

For supervised chat training, create `conversations.jsonl` in this folder. Use one JSON object per line with string fields `prompt` and `response`:

```json
{"prompt":"User: Hi!\\nFCT:","response":"Hello! How can I help?"}
{"prompt":"User: What is a Transformer?\\nFCT:","response":"A Transformer is a neural network architecture that uses attention to process sequences."}
```

Run `python model/train_chat.py --data model/data/conversations.jsonl`.
The prompt supplies context; the response is what the model is trained to predict.


## Multi-turn conversation training

You can store a complete chat as one JSONL row. The trainer creates a
supervised target for each assistant turn and includes all earlier turns as
context. Keep every turn together with a stable conversation_id:

```json
{"conversation_id":"chat-001","messages":[{"role":"user","content":"My project is FroggyAI."},{"role":"assistant","content":"Got it. We are discussing FroggyAI."},{"role":"user","content":"What is my project called?"},{"role":"assistant","content":"Your project is called FroggyAI."}]}
```

The trainer splits by conversation ID into training, validation, and held-out
test sets so turns from one chat cannot leak across partitions. It reports
held-out test loss after training. Begin with at least 1,000 varied, reviewed
examples; broad language ability requires much larger high-quality corpora.
More steps on a tiny dataset mostly increase memorization.
