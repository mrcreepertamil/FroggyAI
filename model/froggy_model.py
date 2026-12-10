"""FCT: Froggy Conversation Transformer v2.

FCT v2 is a decoder-only causal Transformer trained from random initialization.
It uses the existing UTF-8 byte tokenizer for compatibility with the current
data pipeline. It does not load or call any external pretrained model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import functional as F

FCT_VERSION = "2.0.0"
FCT_ARCHITECTURE = "decoder-only-causal-transformer-v2"
FCT13_VERSION = "1.3.0"
FCT13_ARCHITECTURE = "decoder-only-causal-transformer-v2-sparse-moe"
FCT_TOKENIZER = "utf8-byte-v1"
LEGACY_ARCHITECTURE = "causal-encoder-decoder-transformer"
LEGACY_VERSION = "1.0.0"


class SparseMoE(nn.Module):
    """Small top-1 sparse mixture-of-experts adapter for FCT 1.3.

    Each token is routed to one expert. This is an experimental, compact
    adaptation of the MoE idea, not a reproduction of DeepSeekMoE.
    """

    def __init__(
        self, n_embd: int, num_experts: int, aux_loss_weight: float = 0.01
    ) -> None:
        super().__init__()
        if num_experts < 2:
            raise ValueError("num_experts must be at least 2")
        if aux_loss_weight < 0:
            raise ValueError("aux_loss_weight cannot be negative")
        self.num_experts = num_experts
        self.aux_loss_weight = aux_loss_weight
        self.router = nn.Linear(n_embd, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.GELU(),
                nn.Linear(4 * n_embd, n_embd),
            )
            for _ in range(num_experts)
        ])

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original_shape = hidden.shape
        flat = hidden.reshape(-1, hidden.shape[-1])
        probabilities = F.softmax(self.router(flat).float(), dim=-1)
        selected = probabilities.argmax(dim=-1)
        selected_weights = probabilities.gather(1, selected.unsqueeze(1)).to(flat.dtype)
        output = torch.zeros_like(flat)

        for expert_id, expert in enumerate(self.experts):
            token_indices = torch.nonzero(
                selected == expert_id, as_tuple=False
            ).flatten()
            if token_indices.numel() == 0:
                continue
            expert_input = flat.index_select(0, token_indices)
            expert_output = expert(expert_input)
            expert_output = expert_output * selected_weights.index_select(0, token_indices)
            output = output.index_copy(0, token_indices, expert_output)

        assignment_fraction = F.one_hot(
            selected, num_classes=self.num_experts
        ).float().mean(dim=0)
        mean_probability = probabilities.mean(dim=0)
        balance_loss = self.num_experts * torch.sum(
            assignment_fraction * mean_probability
        )
        return output.reshape(original_shape), balance_loss


class FCT(nn.Module):
    """Decoder-only Transformer language model with causal self-attention."""

    def __init__(
        self,
        vocab_size: int = 256,
        block_size: int = 512,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 4,
        dropout: float = 0.1,
        num_experts: int = 0,
        moe_aux_loss_weight: float = 0.01,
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
        if num_experts not in (0,) and num_experts < 2:
            raise ValueError("num_experts must be 0 (disabled) or at least 2")
        if moe_aux_loss_weight < 0:
            raise ValueError("moe_aux_loss_weight cannot be negative")

        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=n_embd,
            nhead=n_head,
            dim_feedforward=4 * n_embd,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.moe = (
            SparseMoE(n_embd, num_experts, moe_aux_loss_weight)
            if num_experts >= 2 else None
        )
        self.final_norm = nn.LayerNorm(n_embd)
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
        hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
        hidden = self.dropout(hidden)
        causal_mask = torch.triu(
            torch.ones(
                sequence_length, sequence_length,
                device=token_ids.device, dtype=torch.bool,
            ),
            diagonal=1,
        )
        hidden = self.blocks(hidden, mask=causal_mask)
        moe_balance_loss = None
        if self.moe is not None:
            moe_output, moe_balance_loss = self.moe(hidden)
            hidden = hidden + moe_output
        logits = self.language_head(self.final_norm(hidden))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            if moe_balance_loss is not None:
                loss = loss + self.moe.aux_loss_weight * moe_balance_loss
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


class LegacyFCT(nn.Module):
    """FCT 1.0 encoder-decoder retained solely to load old checkpoints."""

    def __init__(
        self, vocab_size: int = 256, block_size: int = 128,
        n_embd: int = 128, n_head: int = 4, n_layer: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if n_embd <= 0 or n_head <= 0 or n_layer <= 0:
            raise ValueError("n_embd, n_head, and n_layer must be positive")
        if block_size < 1 or n_embd % n_head != 0:
            raise ValueError("Invalid block_size or attention dimensions")
        if vocab_size != 256 or not 0.0 <= dropout < 1.0:
            raise ValueError("Invalid vocabulary size or dropout")

        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_embd, nhead=n_head, dim_feedforward=4 * n_embd,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=n_embd, nhead=n_head, dim_feedforward=4 * n_embd,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layer)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layer)
        self.encoder_norm = nn.LayerNorm(n_embd)
        self.decoder_norm = nn.LayerNorm(n_embd)
        self.language_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.language_head.weight = self.token_embedding.weight
        self.apply(FCT._init_weights)

    def forward(self, token_ids, targets=None):
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        _, length = token_ids.shape
        if length < 1 or length > self.block_size:
            raise ValueError("Invalid sequence length")
        if targets is not None and targets.shape != token_ids.shape:
            raise ValueError("targets must have the same shape as token_ids")
        positions = torch.arange(length, device=token_ids.device)
        embedded = self.dropout(
            self.token_embedding(token_ids) + self.position_embedding(positions)
        )
        mask = torch.triu(
            torch.ones(length, length, device=token_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        memory = self.encoder(self.encoder_input(embedded), mask=mask)
        memory = self.encoder_norm(memory)
        decoded = self.decoder(
            tgt=embedded, memory=memory, tgt_mask=mask, memory_mask=mask
        )
        logits = self.language_head(self.decoder_norm(decoded))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1), ignore_index=-100,
            )
        return logits, loss

    @staticmethod
    def encoder_input(embedded):
        return embedded

    @torch.no_grad()
    def generate(self, token_ids, max_new_tokens=200, temperature=0.8, top_k=40):
        if token_ids.ndim != 2 or token_ids.shape[1] < 1:
            raise ValueError("token_ids must have shape [batch, non-empty sequence]")
        if max_new_tokens < 0 or temperature <= 0 or top_k < 0:
            raise ValueError("Invalid generation parameters")
        for _ in range(max_new_tokens):
            logits, _ = self(token_ids[:, -self.block_size :])
            next_logits = logits[:, -1, :] / temperature
            if top_k > 0:
                k = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, k).values[:, [-1]]
                next_logits = next_logits.masked_fill(
                    next_logits < threshold, float("-inf")
                )
            next_token = torch.multinomial(F.softmax(next_logits, dim=-1), 1)
            token_ids = torch.cat((token_ids, next_token), dim=1)
        return token_ids


def model_from_checkpoint(checkpoint: dict) -> nn.Module:
    """Construct the matching model class without breaking FCT 1.0 checkpoints."""
    config = checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing model_config")
    architecture = checkpoint.get("architecture")
    if architecture in (FCT_ARCHITECTURE, FCT13_ARCHITECTURE):
        model_class = FCT
    elif architecture in (None, LEGACY_ARCHITECTURE):
        model_class = LegacyFCT
    else:
        raise ValueError(f"Unsupported FCT checkpoint architecture: {architecture}")
    return model_class(**config)


# Backward-compatible import name for older local scripts.
FroggyGPT = FCT
