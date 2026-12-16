#!/usr/bin/env python3
"""4M-style target masking for tokenized modalities.

4M does not decode every masked token.  It samples a fixed target budget from
the remaining tokens, allocating that budget across modalities.  The paper's
reference target budget is 128 tokens (Figure 6 / Table 19); this is the
default here, capped by the number of available dataset targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def allocate_capacity(lengths: list[int], capacity: int) -> list[int]:
    """Allocate a global target budget proportionally using largest remainder."""
    total = sum(lengths)
    if total == 0 or capacity <= 0:
        return [0] * len(lengths)
    capacity = min(capacity, total)
    raw = np.asarray(lengths, dtype=float) / total * capacity
    result = np.floor(raw).astype(int)
    remaining = capacity - int(result.sum())
    order = np.argsort(-(raw - result))
    for idx in order[:remaining]:
        result[idx] += 1
    return result.tolist()


def sample_targets(
    modalities: dict[str, np.ndarray],
    capacity: int = 128,
    capacity_fraction: float | None = None,
    seed: int | None = 0,
):
    """Sample disjoint 4M target tokens from one or more tokenized modalities.

    Arrays may be dense `(batch, length)` or object arrays of variable-length
    rows. The returned dictionary contains per-modality target positions and
    labels, plus a boolean target mask aligned to each input array.
    """
    rng = np.random.default_rng(seed)
    names = list(modalities)
    rows_by_modality = {}
    n_samples = None
    for name in names:
        arr = modalities[name]
        rows = [np.asarray(x) for x in arr] if arr.dtype == object or arr.ndim == 1 else [arr[i] for i in range(arr.shape[0])]
        rows_by_modality[name] = rows
        if n_samples is None:
            n_samples = len(rows)
        elif len(rows) != n_samples:
            raise ValueError("all modalities must have the same number of samples")
    if capacity_fraction is not None:
        if not 0 <= capacity_fraction <= 1:
            raise ValueError("capacity_fraction must be between 0 and 1")
        capacity = None
    result = {"target_positions": {}, "target_labels": {}, "target_mask": {}, "budgets": {name: [] for name in names}}
    masks = {name: [np.zeros(len(row), dtype=bool) for row in rows_by_modality[name]] for name in names}
    positions = {name: [] for name in names}
    for sample_idx in range(n_samples):
        lengths = [len(rows_by_modality[name][sample_idx]) for name in names]
        sample_capacity = int(round(sum(lengths) * capacity_fraction)) if capacity_fraction is not None else capacity
        budgets = allocate_capacity(lengths, sample_capacity)
        for name, budget in zip(names, budgets):
            result["budgets"][name].append(budget)
            row = rows_by_modality[name][sample_idx]
            chosen = rng.choice(len(row), size=budget, replace=False) if budget else np.empty(0, dtype=int)
            masks[name][sample_idx][chosen] = True
            positions[name].extend((sample_idx, int(token_idx)) for token_idx in chosen)
    for name in names:
        rows = rows_by_modality[name]
        result["target_positions"][name] = np.asarray(positions[name], dtype=np.int64).reshape(-1, 2)
        result["target_labels"][name] = np.asarray([row[masks[name][i]].copy() for i, row in enumerate(rows)], dtype=object)
        result["target_mask"][name] = np.asarray(masks[name], dtype=object)
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, action="append", required=True, help="NPZ input; repeat for multiple modalities")
    p.add_argument("--key", action="append", help="Token key corresponding to each --input")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--capacity", type=int, default=128, help="Global target-token budget; paper reference is 128")
    p.add_argument("--capacity-fraction", type=float, default=None, help="Override capacity as a fraction of all available targets")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    keys = args.key or [None] * len(args.input)
    if len(keys) != len(args.input):
        p.error("provide one --key per --input")
    modalities = {}
    sources = {}
    for path, key in zip(args.input, keys):
        data = np.load(path, allow_pickle=True)
        key = key or next((x for x in ("input_ids", "region_ids", "ocr_token_ids") if x in data.files), None)
        if key is None:
            raise ValueError(f"no token key found in {path}")
        name = path.stem
        modalities[name] = data[key]
        sources[name] = {"path": str(path), "key": key}
    result = sample_targets(modalities, args.capacity, args.capacity_fraction, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output = {"target_positions__" + k: v for k, v in result["target_positions"].items()}
    output.update({"target_labels__" + k: v for k, v in result["target_labels"].items()})
    output.update({"target_mask__" + k: v for k, v in result["target_mask"].items()})
    np.savez_compressed(args.output, **output)
    metadata = {"sources": sources, "capacity": args.capacity, "capacity_fraction": args.capacity_fraction, "seed": args.seed, "budgets_per_sample": result["budgets"], "reference": "4M Figure 6 / Table 19 target budget 128 per training example"}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {args.output}: budgets={result['budgets']}")


if __name__ == "__main__":
    main()
