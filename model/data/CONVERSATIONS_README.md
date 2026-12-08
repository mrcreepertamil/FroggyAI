# FCT training data

Create `conversations.jsonl` in this folder. It is intentionally not committed;
keep datasets local unless you explicitly choose to publish them.

Each line must be one JSON object with a prompt and a target response:

```json
{"prompt":"User: Hi!\nFCT:","response":"Hello! How can I help?"}
{"prompt":"User: What is a Transformer?\nFCT:","response":"A Transformer is a neural network architecture that uses attention to process sequences."}
```

Use many varied, accurate examples written by you or licensed for this purpose.
Keep examples in the language and style you want FCT to learn. Review examples
for mistakes, bias, personal information, and unsafe instructions before training.

Do not include passwords, private conversations, personal records, or other
sensitive information. Do not use material unless you have permission to use it.

The trainer masks prompt tokens from the loss and learns to predict response
tokens given the prompt. A tiny dataset can cause memorization and poor
responses; more examples do not automatically guarantee quality.
