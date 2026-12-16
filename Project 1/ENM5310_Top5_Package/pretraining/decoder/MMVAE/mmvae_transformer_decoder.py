#!/usr/bin/env python3
"""Transformer decoders matching the Run23 MMVAE decoder contract."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class MMVAETransformerDecoderConfig:
    hidden_dim: int = 1536
    token_dim: int = 256
    depth: int = 4
    heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    patch_size: int = 16
    max_output_tokens: int = 512
    conditioning_mode: str = "film"


class MMVAETransformerDecoder(nn.Module):
    """Decode a latent vector into continuous or discrete modality tokens.

    The module follows Run23's decoder interface: ``set_context`` followed by
    ``forward(z)``. Continuous outputs are reconstructed patch-wise and then
    flattened; integer-token modalities return vocabulary logits. Optional
    masks are used to zero loss targets outside selected reconstruction tokens
    by returning ``target_mask`` alongside the predictions.
    """

    def __init__(self, z_dim: int, ctx_dim: int, output_dim: int, config: MMVAETransformerDecoderConfig | None = None, vocab_size: int | None = None, output_channels: int = 1):
        super().__init__()
        self.config, self.output_dim, self.vocab_size = config or MMVAETransformerDecoderConfig(), output_dim, vocab_size
        self.ctx = None
        self.latent_projection = nn.Linear(z_dim, self.config.token_dim)
        self.context_projection = nn.Linear(ctx_dim, self.config.token_dim) if ctx_dim else None
        # MMVAE reconstruction must preserve the declared output dimension;
        # truncating queries would silently drop genomic features. For very
        # long token targets, callers should decode explicit chunks instead.
        self.n_tokens = max(1, (output_dim + self.config.patch_size * output_channels - 1) // (self.config.patch_size * output_channels))
        self.queries = nn.Parameter(torch.randn(1, self.n_tokens, self.config.token_dim) * 0.02)
        self.positions = nn.Embedding(self.n_tokens, self.config.token_dim)
        layer = nn.TransformerDecoderLayer(
            d_model=self.config.token_dim, nhead=self.config.heads,
            dim_feedforward=int(self.config.token_dim * self.config.mlp_ratio),
            dropout=self.config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, self.config.depth)
        self.norm = nn.LayerNorm(self.config.token_dim)
        out_dim = vocab_size if vocab_size is not None else self.config.patch_size * output_channels
        self.output_head = nn.Linear(self.config.token_dim, out_dim)
        self.output_channels = output_channels

    def set_context(self, ctx: Tensor) -> None:
        self.ctx = ctx

    def forward(self, z: Tensor, target_mask: Tensor | None = None, output_shape: tuple[int, ...] | None = None):
        memory = self.latent_projection(z).unsqueeze(1)
        if self.ctx is not None:
            memory = memory + self.context_projection(self.ctx).unsqueeze(1)
        q = self.queries + self.positions(torch.arange(self.n_tokens, device=z.device))[None]
        h = self.norm(self.transformer(q.expand(z.shape[0], -1, -1), memory))
        prediction = self.output_head(h)
        if self.vocab_size is None:
            prediction = prediction.flatten(1)
            prediction = prediction[:, :self.output_dim]
            if output_shape is not None:
                prediction = prediction.view(z.shape[0], *output_shape)
        result = {"prediction": prediction}
        if target_mask is not None:
            result["target_mask"] = target_mask
        return result


__all__ = ["MMVAETransformerDecoder", "MMVAETransformerDecoderConfig"]
