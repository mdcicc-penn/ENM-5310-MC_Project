#!/usr/bin/env python3
"""MAE-style random token masking for every tokenization output schema.

The masker treats the first token-like array in an NPZ as the input sequence,
but also accepts an explicit key. Variable-length object arrays are padded and
returned with an attention mask. Original tokens are retained as labels and
masked positions are replaced by ``mask_value``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def mask_tokens(
    tokens: np.ndarray,
    mask_ratio: float = 0.75,
    mask_value: int | float = 0,
    seed: int | None = None,
):
    """Mask tokens independently per sample and return MAE inputs/targets."""
    if not 0.0 <= mask_ratio <= 1.0:
        raise ValueError("mask_ratio must be between 0 and 1")
    rng = np.random.default_rng(seed)
    variable = tokens.dtype == object or tokens.ndim == 1
    if variable:
        rows = [np.asarray(row) for row in tokens]
        width = max((len(row) for row in rows), default=0)
        dtype = np.result_type(*[row.dtype for row in rows], type(mask_value)) if rows else np.asarray(mask_value).dtype
        original = np.full((len(rows), width), mask_value, dtype=dtype)
        valid = np.zeros((len(rows), width), dtype=bool)
        for i, row in enumerate(rows):
            original[i, : len(row)] = row
            valid[i, : len(row)] = True
    else:
        if tokens.ndim < 2:
            raise ValueError("tokens must have a sequence dimension")
        original = np.array(tokens, copy=True)
        valid = np.ones(original.shape[:2], dtype=bool)

    masked = np.array(original, copy=True)
    mask = np.zeros(valid.shape, dtype=bool)
    for i in range(len(original)):
        eligible = np.flatnonzero(valid[i])
        count = int(round(len(eligible) * mask_ratio))
        if count:
            chosen = rng.choice(eligible, size=count, replace=False)
            mask[i, chosen] = True
            masked[i, chosen] = mask_value
    return masked, original, mask, valid


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--key", default=None, help="NPZ token key; defaults to the first token-like key")
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--mask-value", type=float, default=0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    data = np.load(args.input, allow_pickle=True)
    key = args.key
    if key is None:
        candidates = [k for k in data.files if k in {"input_ids", "region_ids", "ocr_token_ids"}]
        if not candidates:
            raise ValueError(f"No token key found in {data.files}; pass --key explicitly")
        key = candidates[0]
    masked, labels, mask, valid = mask_tokens(data[key], args.mask_ratio, args.mask_value, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {k: data[k] for k in data.files if k != key}
    output.update({"input_ids": masked, "labels": labels, "mask": mask, "attention_mask": valid})
    np.savez_compressed(args.output, **output)
    metadata = {"input": str(args.input), "source_key": key, "mask_ratio": args.mask_ratio, "mask_value": args.mask_value, "seed": args.seed, "valid_tokens": int(valid.sum()), "masked_tokens": int(mask.sum())}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {args.output}: {mask.sum()} masked / {valid.sum()} valid tokens")


if __name__ == "__main__":
    main()
