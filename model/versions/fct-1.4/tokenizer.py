"""Train and use the versioned BPE tokenizer for FCT 1.4."""
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

SPECIAL_TOKENS = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]


def train_tokenizer(corpus_path: str, output_path: str, vocab_size: int = 16000):
    source = Path(corpus_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    minimum_vocab = len(SPECIAL_TOKENS) + 256
    if vocab_size < minimum_vocab:
        raise ValueError(f"vocab_size must be at least {minimum_vocab} for all byte values and special tokens")
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train([str(source)], trainer)
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<|bos|> $A <|eos|>",
        pair="<|bos|> $A <|eos|> $B:1 <|eos|>",
        special_tokens=[("<|bos|>", tokenizer.token_to_id("<|bos|>")),
                        ("<|eos|>", tokenizer.token_to_id("<|eos|>"))],
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(output_path)
    return tokenizer


def load_tokenizer(path: str):
    return Tokenizer.from_file(path)
