#!/usr/bin/env python3
"""Create Parquet input for custom hg19 Atacformer pretraining."""

from __future__ import annotations

import argparse
import pickle
import tempfile
from pathlib import Path

import numpy as np

DATASET_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "ENM5310_Colab_Dataset").is_dir()
)
DEFAULT_CACHE = DATASET_ROOT / "ENM5310_Colab_Dataset" / "data" / "Chr19_chr20_gsm3271348_3271349_cached"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--universe", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    from datasets import Dataset
    from atacformer import TrainingTokenizer
    from gtars.models import RegionSet

    with (args.cache_dir / "atac_raw_chr19_chr20_val7_val15_400bins_aligned.pkl").open("rb") as f:
        atac = np.asarray(pickle.load(f), dtype=np.float32)
    with (args.cache_dir / "sample_regions_chr19_chr20_2mb.pkl").open("rb") as f:
        regions = pickle.load(f).reset_index(drop=True)
    n = len(atac) if args.limit is None else min(int(args.limit), len(atac))
    tokenizer = TrainingTokenizer(str(args.universe))
    rows = {"input_ids": [], "sample_id": [], "chrom": [], "start_bp": [], "end_bp": []}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".bed", delete=True) as bed:
        for idx in range(n):
            row = regions.iloc[idx]
            start, end = int(row.start_bp), int(row.end_bp)
            size = (end - start) // 400
            bed.seek(0)
            bed.truncate(0)
            for bin_idx in np.flatnonzero(np.any(atac[idx] > args.threshold, axis=1)):
                left = start + int(bin_idx) * size
                bed.write(f"{row.chrom}\t{left}\t{left + size}\n")
            bed.flush()
            # TrainingTokenizer accepts a BED universe and returns integer IDs.
            tokenized = tokenizer(RegionSet.from_bed(bed.name))["input_ids"]
            rows["input_ids"].append(list(map(int, tokenized)))
            rows["sample_id"].append(idx)
            rows["chrom"].append(str(row.chrom))
            rows["start_bp"].append(start)
            rows["end_bp"].append(end)
            if (idx + 1) % 100 == 0 or idx + 1 == n:
                print(f"processed {idx + 1}/{n}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict(rows).to_parquet(str(args.output))
    print(f"wrote {args.output}: {n} samples")


if __name__ == "__main__":
    main()

