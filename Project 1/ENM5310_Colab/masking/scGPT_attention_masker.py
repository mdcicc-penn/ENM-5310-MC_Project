#!/usr/bin/env python3
"""scGPT-style masking and attention visibility for tokenized modalities.

scGPT masks expression/value positions at a default 15% rate and uses a
specialized attention pattern: known tokens provide context, while an unknown
query can attend to known tokens and itself. This adapter applies the same
state masking to any tokenizer output in ``ENM5310_proj/tokenization``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def attention_mask_tokens(
    tokens: np.ndarray,
    mask_ratio: float = 0.15,
    mask_value: int | float = -1,
    seed: int | None = 0,
    return_attention: bool = False,
):
    """Return masked inputs, labels, target mask, padding mask and visibility.

    Masking is performed independently per sample. ``known_mask`` identifies
    context tokens. If requested, ``attention`` is a compact object array of
    boolean matrices where query rows attend to all known keys and themselves.
    """
    if not 0 <= mask_ratio <= 1:
        raise ValueError("mask_ratio must be between 0 and 1")
    rng = np.random.default_rng(seed)
    rows = [np.asarray(x) for x in tokens] if tokens.dtype == object or tokens.ndim == 1 else [tokens[i] for i in range(tokens.shape[0])]
    width = max((len(x) for x in rows), default=0)
    dtype = np.result_type(*(x.dtype for x in rows), type(mask_value)) if rows else np.asarray(mask_value).dtype
    masked = np.full((len(rows), width), mask_value, dtype=dtype)
    labels = np.full((len(rows), width), mask_value, dtype=dtype)
    valid = np.zeros((len(rows), width), dtype=bool)
    target = np.zeros((len(rows), width), dtype=bool)
    for i, row in enumerate(rows):
        length = len(row)
        masked[i, :length] = row
        labels[i, :length] = row
        valid[i, :length] = True
        count = int(round(length * mask_ratio))
        if count:
            chosen = rng.choice(length, size=count, replace=False)
            target[i, chosen] = True
            masked[i, chosen] = mask_value
    known = valid & ~target
    attention = None
    if return_attention:
        attention = np.empty(len(rows), dtype=object)
        for i, row in enumerate(rows):
            length = len(row)
            allowed_keys = np.flatnonzero(known[i, :length])
            matrix = np.zeros((length, length), dtype=bool)
            matrix[:, allowed_keys] = True
            matrix[np.arange(length), np.arange(length)] = True
            attention[i] = matrix
    return masked, labels, target, valid, known, attention


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--key", default=None)
    p.add_argument("--mask-ratio", type=float, default=0.15)
    p.add_argument("--mask-value", type=float, default=-1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attention-matrix", action="store_true", help="also save dense per-sample attention matrices")
    args = p.parse_args()
    data = np.load(args.input, allow_pickle=True)
    key = args.key or next((x for x in ("input_ids", "region_ids", "ocr_token_ids") if x in data.files), None)
    if key is None:
        raise ValueError(f"no token key found in {data.files}; pass --key")
    masked, labels, target, valid, known, attention = attention_mask_tokens(data[key], args.mask_ratio, args.mask_value, args.seed, args.attention_matrix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {k: data[k] for k in data.files if k != key}
    output.update({"input_ids": masked, "labels": labels, "target_mask": target, "valid_mask": valid, "known_mask": known})
    if attention is not None:
        output["attention"] = attention
    np.savez_compressed(args.output, **output)
    metadata = {"source": str(args.input), "source_key": key, "mask_ratio": args.mask_ratio, "mask_value": args.mask_value, "seed": args.seed, "masked_tokens": int(target.sum()), "valid_tokens": int(valid.sum()), "attention_rule": "each query attends to all known tokens and itself", "attention_matrix_saved": args.attention_matrix}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {args.output}: {target.sum()} masked / {valid.sum()} valid tokens")


if __name__ == "__main__":
    main()
