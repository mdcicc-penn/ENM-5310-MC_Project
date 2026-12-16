#!/usr/bin/env python3
"""STM-style selective token masking for genomic tokenizer outputs.

The STM paper filters high-perplexity tokens. Genomic tokenizers do not expose
per-token language-model perplexities, so this utility accepts external scores
or uses corpus token rarity as an explicit, deterministic proxy. The default
selection fraction is 0.24, matching the paper's strongest ~20--24% setting.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def selective_mask(
    tokens: np.ndarray,
    scores: np.ndarray | None = None,
    selection_fraction: float = 0.24,
    mask_value: int | float = -1,
    seed: int | None = 0,
):
    if not 0 <= selection_fraction <= 1:
        raise ValueError("selection_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    rows = [np.asarray(x) for x in tokens] if tokens.dtype == object or tokens.ndim == 1 else [tokens[i] for i in range(tokens.shape[0])]
    width = max((len(x) for x in rows), default=0)
    dtype = np.result_type(*(x.dtype for x in rows), type(mask_value)) if rows else np.asarray(mask_value).dtype
    masked = np.full((len(rows), width), mask_value, dtype=dtype)
    labels = np.full((len(rows), width), mask_value, dtype=dtype)
    selected = np.zeros((len(rows), width), dtype=bool)
    if scores is not None:
        score_rows = [np.asarray(x, dtype=float) for x in scores] if scores.dtype == object or scores.ndim == 1 else [scores[i] for i in range(scores.shape[0])]
        if len(score_rows) != len(rows) or any(len(a) != len(b) for a, b in zip(rows, score_rows)):
            raise ValueError("scores must match token rows")
    else:
        counts = Counter(x.item() if hasattr(x, "item") else x for row in rows for x in row)
        total = max(sum(counts.values()), 1)
        score_rows = [np.asarray([-np.log(counts[x.item() if hasattr(x, "item") else x] / total) for x in row], dtype=float) for row in rows]
    for i, (row, score) in enumerate(zip(rows, score_rows)):
        masked[i, :len(row)] = row
        labels[i, :len(row)] = row
        count = int(round(len(row) * selection_fraction))
        if count:
            # Stable high-score selection with random tie-breaking.
            jitter = rng.random(len(score)) * 1e-12
            chosen = np.argsort(-(score + jitter))[:count]
            selected[i, chosen] = True
            masked[i, chosen] = mask_value
    return masked, labels, selected, score_rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--key", default=None)
    p.add_argument("--scores", type=Path, help="NPZ containing matching per-token high-perplexity scores")
    p.add_argument("--score-key", default="scores")
    p.add_argument("--selection-fraction", type=float, default=0.24)
    p.add_argument("--mask-value", type=float, default=-1)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    data = np.load(args.input, allow_pickle=True)
    key = args.key or next((x for x in ("input_ids", "region_ids", "ocr_token_ids") if x in data.files), None)
    if key is None:
        raise ValueError(f"no token key found in {data.files}; pass --key")
    scores = None
    score_source = "corpus token rarity proxy"
    if args.scores:
        score_data = np.load(args.scores, allow_pickle=True)
        scores = score_data[args.score_key]
        score_source = str(args.scores)
    masked, labels, selected, score_rows = selective_mask(data[key], scores, args.selection_fraction, args.mask_value, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {k: data[k] for k in data.files if k != key}
    output.update({"input_ids": masked, "labels": labels, "selective_mask": selected})
    np.savez_compressed(args.output, **output)
    metadata = {"source": str(args.input), "source_key": key, "score_source": score_source, "selection_fraction": args.selection_fraction, "mask_value": args.mask_value, "seed": args.seed, "selected_tokens": int(selected.sum()), "total_tokens": int(sum(len(x) for x in (data[key] if data[key].dtype == object else data[key]))), "paper_reference": "STM high-perplexity filtering; approximately 20--24% selected"}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {args.output}: {selected.sum()} selected / {metadata['total_tokens']} tokens")


if __name__ == "__main__":
    main()
