#!/usr/bin/env python3
"""Modality-agnostic MAE-style Transformer encoder for genomic token streams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn


@dataclass
class MAEEncoderConfig:
    dim: int = 256
    depth: int = 6
    heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_position_embeddings: int = 8192
    max_visible_tokens: int = 1024
    continuous_dim: int = 1
    mask_value: float = 0.0


class MAEEncoder(nn.Module):
    """Encode visible tokens from all modalities into one shared sequence.

    ``modalities`` maps names to tensors shaped ``(batch, length)`` or
    ``(batch, length, features)``. Integer tensors use modality-specific
    embedding tables; floating tensors use modality-specific linear
    projections. ``masks`` may contain the masking outputs from MAE, 4M,
    scGPT, or STM. True entries are treated as hidden/target tokens.

    The encoder removes hidden tokens before attention, which is important for
    Hi-C sequences whose k-mer/BPE token counts can be hundreds of thousands.
    ``max_visible_tokens`` provides a deterministic memory bound.
    """

    def __init__(self, config: MAEEncoderConfig, vocab_sizes: Mapping[str, int], modality_dims: Mapping[str, int] | None = None):
        super().__init__()
        self.config = config
        self.vocab_sizes = dict(vocab_sizes)
        modality_dims = modality_dims or {}
        self.token_embeddings = nn.ModuleDict({
            name: nn.Embedding(size, config.dim) for name, size in self.vocab_sizes.items()
        })
        self.value_projections = nn.ModuleDict({
            name: nn.Linear(modality_dims.get(name, config.continuous_dim), config.dim)
            for name in modality_dims
        })
        # Stable ordering is required because the embedding row IDs are part
        # of checkpoints loaded by separate evaluation processes.
        modality_names = list(dict.fromkeys([*self.vocab_sizes, *modality_dims]))
        self.modality_embeddings = nn.Embedding(len(modality_names), config.dim)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.dim)
        layer = nn.TransformerEncoderLayer(
            d_model=config.dim, nhead=config.heads,
            dim_feedforward=int(config.dim * config.mlp_ratio),
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=config.depth)
        self.norm = nn.LayerNorm(config.dim)
        self._modality_ids = {name: i for i, name in enumerate(modality_names)}

    def _embed(self, name: str, values: Tensor) -> Tensor:
        if values.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            if name not in self.token_embeddings:
                raise KeyError(f"no vocabulary size configured for integer modality {name!r}")
            return self.token_embeddings[name](values.long())
        if values.ndim == 2:
            values = values.unsqueeze(-1)
        if name not in self.value_projections:
            self.value_projections[name] = nn.Linear(values.shape[-1], self.config.dim).to(values.device)
        return self.value_projections[name](values.float())

    @staticmethod
    def _find_mask(name: str, masks: Mapping[str, Tensor] | None, length: int, batch: int, device) -> Tensor:
        if masks is None or name not in masks:
            return torch.zeros((batch, length), dtype=torch.bool, device=device)
        mask = masks[name].to(device)
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if mask.ndim != 2 or mask.shape != (batch, length):
            raise ValueError(f"mask for {name!r} must have shape {(batch, length)}, got {tuple(mask.shape)}")
        return mask

    def forward(self, modalities: Mapping[str, Tensor], masks: Mapping[str, Tensor] | None = None, valid_masks: Mapping[str, Tensor] | None = None):
        if not modalities:
            raise ValueError("at least one modality is required")
        embedded, visible_masks, names = [], [], []
        batch = next(iter(modalities.values())).shape[0]
        device = next(iter(modalities.values())).device
        for name, values in modalities.items():
            if values.shape[0] != batch:
                raise ValueError("all modalities must have the same batch size")
            x = self._embed(name, values)
            length = x.shape[1]
            hidden = self._find_mask(name, masks, length, batch, device)
            valid = self._find_mask(name, valid_masks, length, batch, device) if valid_masks else torch.ones((batch, length), dtype=torch.bool, device=device)
            visible = valid & ~hidden
            pos = torch.arange(length, device=device).clamp_max(self.config.max_position_embeddings - 1)
            x = x + self.position_embeddings(pos)[None, :, :] + self.modality_embeddings.weight[self._modality_ids[name]][None, None, :]
            embedded.append(x); visible_masks.append(visible); names.extend([name] * length)
        all_x = torch.cat(embedded, dim=1)
        all_visible = torch.cat(visible_masks, dim=1)
        # Keep a fixed memory budget per example; random subsampling preserves
        # coverage better than taking only the first genomic modality.
        if all_x.shape[1] > self.config.max_visible_tokens:
            selected = torch.zeros_like(all_visible)
            for i in range(batch):
                idx = torch.nonzero(all_visible[i], as_tuple=False).flatten()
                if len(idx) > self.config.max_visible_tokens:
                    perm = torch.randperm(len(idx), device=device)[: self.config.max_visible_tokens]
                    idx = idx[perm]
                selected[i, idx] = True
            all_visible = selected
        max_len = int(all_visible.sum(dim=1).max().item()) if batch else 0
        packed = all_x.new_zeros((batch, max_len, self.config.dim))
        padding = torch.ones((batch, max_len), dtype=torch.bool, device=device)
        indices = torch.full((batch, max_len), -1, dtype=torch.long, device=device)
        for i in range(batch):
            idx = torch.nonzero(all_visible[i], as_tuple=False).flatten()
            packed[i, :len(idx)] = all_x[i, idx]
            padding[i, :len(idx)] = False
            indices[i, :len(idx)] = idx
        encoded = self.norm(self.transformer(packed, src_key_padding_mask=padding))
        return {"last_hidden_state": encoded, "attention_mask": ~padding, "visible_indices": indices, "modality_lengths": {name: x.shape[1] for name, x in zip(modalities, embedded)}}


__all__ = ["MAEEncoder", "MAEEncoderConfig"]
