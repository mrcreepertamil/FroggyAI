# FroggyGPT training data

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
