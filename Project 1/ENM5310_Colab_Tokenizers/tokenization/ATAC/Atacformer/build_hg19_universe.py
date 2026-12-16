#!/usr/bin/env python3
"""Build an hg19 Atacformer universe from Run 23 ATAC coverage bins."""

from __future__ import annotations

import argparse
import pickle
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
    p.add_argument("--output", type=Path, required=True, help="hg19 universe BED")
    p.add_argument("--threshold", type=float, default=0.0)
    args = p.parse_args()

    with (args.cache_dir / "atac_raw_chr19_chr20_val7_val15_400bins_aligned.pkl").open("rb") as f:
        atac = np.asarray(pickle.load(f), dtype=np.float32)
    with (args.cache_dir / "sample_regions_chr19_chr20_2mb.pkl").open("rb") as f:
        regions = pickle.load(f).reset_index(drop=True)
    if atac.shape != (len(regions), 400, 2):
        raise ValueError(f"Expected (N, 400, 2), got {atac.shape}")

    # Collect 5-kb intervals accessible in at least one aligned sample, then
    # merge adjacent intervals into canonical non-overlapping hg19 vocabulary.
    intervals = {}
    for idx, row in regions.iterrows():
        active = np.any(atac[idx] > args.threshold, axis=1)
        size = (int(row.end_bp) - int(row.start_bp)) // 400
        chrom = str(row.chrom)
        intervals.setdefault(chrom, set()).update(
            (int(row.start_bp) + int(bin_idx) * size, int(row.start_bp) + (int(bin_idx) + 1) * size)
            for bin_idx in np.flatnonzero(active)
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.output.open("w", encoding="utf-8") as out:
        for chrom in sorted(intervals):
            sorted_intervals = sorted(intervals[chrom])
            merged = []
            for start, end in sorted_intervals:
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                else:
                    merged.append((start, end))
            for start, end in merged:
                out.write(f"{chrom}\t{start}\t{end}\n")
                count += 1
    print(f"wrote {args.output}: {count} hg19 universe intervals")


if __name__ == "__main__":
    main()

