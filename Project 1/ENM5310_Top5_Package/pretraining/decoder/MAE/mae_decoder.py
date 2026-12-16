#!/usr/bin/env python3
"""MAE-style Transformer decoder for heterogeneous genomic token targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn


@dataclass
class MAEDecoderConfig:
    dim: int = 256
    decoder_dim: int = 256
    depth: int = 4
    heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    max_position_embeddings: int = 8192
    max_target_tokens: int = 1024


class MAEDecoder(nn.Module):
    """Decode encoder-visible states into masked genomic token predictions.

    ``encoder_output`` is the dictionary returned by the project MAE encoder.
    ``targets`` maps modality names to original dense or variable-length token
    arrays. ``target_masks`` identifies positions to reconstruct. Continuous
    targets use linear heads; integer targets use modality-specific logits.
    """

    def __init__(self, config: MAEDecoderConfig, output_dims: Mapping[str, int], vocab_sizes: Mapping[str, int] | None = None, modality_dims: Mapping[str, int] | None = None):
        super().__init__()
        self.config = config
        vocab_sizes, modality_dims = vocab_sizes or {}, modality_dims or {}
        names = list(dict.fromkeys([*output_dims, *vocab_sizes, *modality_dims]))
        self.input_projection = nn.Linear(config.dim, config.decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.decoder_dim))
        self.position = nn.Embedding(config.max_position_embeddings, config.decoder_dim)
        self.modality = nn.Embedding(len(names), config.decoder_dim)
        self.modality_ids = {n: i for i, n in enumerate(names)}
        self.continuous_heads = nn.ModuleDict({n: nn.Linear(config.decoder_dim, modality_dims.get(n, output_dims[n])) for n in output_dims if n not in vocab_sizes})
        self.token_heads = nn.ModuleDict({n: nn.Linear(config.decoder_dim, v) for n, v in vocab_sizes.items()})
        layer = nn.TransformerDecoderLayer(
            d_model=config.decoder_dim, nhead=config.heads,
            dim_feedforward=int(config.decoder_dim * config.mlp_ratio),
            dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, config.depth)
        self.norm = nn.LayerNorm(config.decoder_dim)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, encoder_output: Mapping[str, Tensor], targets: Mapping[str, Tensor], target_masks: Mapping[str, Tensor] | None = None):
        memory = self.input_projection(encoder_output["last_hidden_state"])
        batch, _, device = memory.shape[0], memory.shape[1], memory.device
        predictions, positions = {}, {}
        for name, target in targets.items():
            rows = list(target) if isinstance(target, (list, tuple)) else [target[i] for i in range(batch)]
            lengths = [len(x) for x in rows]
            masks = target_masks.get(name) if target_masks else None
            if masks is None:
                selected = [torch.ones(length, dtype=torch.bool, device=device) for length in lengths]
            else:
                selected = [masks[i].to(device).bool() for i in range(batch)]
            query_rows, pos_rows = [], []
            for i, length in enumerate(lengths):
                idx = torch.nonzero(selected[i][:length], as_tuple=False).flatten()
                if len(idx) > self.config.max_target_tokens:
                    idx = idx[: self.config.max_target_tokens]
                q = self.mask_token[0, 0].expand(len(idx), -1).clone()
                if len(idx):
                    q = q + self.position(idx.clamp_max(self.config.max_position_embeddings - 1))
                    q = q + self.modality.weight[self.modality_ids[name]]
                query_rows.append(q); pos_rows.append(idx)
            max_len = max((len(x) for x in query_rows), default=0)
            qpad = memory.new_zeros((batch, max_len, self.config.decoder_dim)); padding = torch.ones((batch, max_len), dtype=torch.bool, device=device)
            for i, q in enumerate(query_rows):
                qpad[i, :len(q)] = q; padding[i, :len(q)] = False
            decoded = self.norm(self.decoder(qpad, memory, tgt_key_padding_mask=padding))
            head = self.token_heads[name] if name in self.token_heads else self.continuous_heads[name]
            predictions[name] = [head(decoded[i, :len(pos_rows[i])]) for i in range(batch)]
            positions[name] = pos_rows
        return {"predictions": predictions, "target_positions": positions}


__all__ = ["MAEDecoder", "MAEDecoderConfig"]
