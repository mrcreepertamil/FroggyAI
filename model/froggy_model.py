"""FCT: Froggy Conversation Transformer.

An original encoder-decoder Transformer language model initialized from
random weights. It does not load, call, or depend on GPT, Llama, BERT,
or any other pretrained AI model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F


FCT_VERSION = "1.0.0"
FCT_ARCHITECTURE = "causal-encoder-decoder-transformer"
FCT_TOKENIZER = "utf8-byte-v1"


class FCT(nn.Module):
    """Standalone encoder-decoder Transformer trained from random initialization."""

    def __init__(
        self,
        vocab_size: int = 256,
        block_size: int = 128,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_embd <= 0 or n_head <= 0 or n_layer <= 0:
            raise ValueError("n_embd, n_head, and n_layer must be positive")
        if block_size < 1:
            raise ValueError("block_size must be positive")
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if vocab_size != 256:
            raise ValueError("The current UTF-8 byte tokenizer requires vocab_size=256")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_embd,
            nhead=n_head,
            dim_feedforward=4 * n_embd,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=n_embd,
            nhead=n_head,
            dim_feedforward=4 * n_embd,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layer)
        self.encoder_norm = nn.LayerNorm(n_embd)
        self.decoder_norm = nn.LayerNorm(n_embd)
        self.language_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, token_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode the available prefix, then decode it autoregressively.

        A causal mask is applied to both stacks and cross-attention, so a
        position cannot inspect future bytes. This keeps next-byte training
        compatible with the existing text and prompt/response trainers.
        """
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        _, sequence_length = token_ids.shape
        if sequence_length < 1:
            raise ValueError("token_ids must contain at least one token")
        if targets is not None and targets.shape != token_ids.shape:
            raise ValueError("targets must have the same shape as token_ids")
        if sequence_length > self.block_size:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds block size {self.block_size}"
            )

        positions = torch.arange(sequence_length, device=token_ids.device)
        embedded = self.token_embedding(token_ids) + self.position_embedding(positions)
        embedded = self.dropout(embedded)

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=token_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        memory = self.encoder(embedded, mask=causal_mask)
        memory = self.encoder_norm(memory)
        decoded = self.decoder(
            tgt=embedded,
            memory=memory,
            tgt_mask=causal_mask,
            memory_mask=causal_mask,
        )
        logits = self.language_head(self.decoder_norm(decoded))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        if token_ids.ndim != 2 or token_ids.shape[1] < 1:
            raise ValueError("token_ids must have shape [batch, non-empty sequence]")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        if top_k < 0:
            raise ValueError("top_k cannot be negative")

        for _ in range(max_new_tokens):
            context = token_ids[:, -self.block_size :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature

            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, k).values[:, [-1]]
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, float("-inf")
                )

            probabilities = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
            token_ids = torch.cat((token_ids, next_token), dim=1)

        return token_ids


# Backward-compatible import name for older local scripts.
FroggyGPT = FCT
