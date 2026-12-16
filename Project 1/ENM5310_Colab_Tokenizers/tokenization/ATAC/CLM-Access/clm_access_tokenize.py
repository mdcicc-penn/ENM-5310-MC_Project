#!/usr/bin/env python3
"""Create CLM-Access-style ATAC tokens from the Run 23 hg19 cache.

This is an adapter for the available bulk/windowed Run 23 tracks.  It is not
the original single-cell CLM-Access preprocessing pipeline: each row is one
aligned genomic window, and tokens are fixed genomic patches containing pooled
ATAC signal.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

DATASET_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "ENM5310_Colab_Dataset").is_dir()
)
DEFAULT_CACHE = DATASET_ROOT / "ENM5310_Colab_Dataset" / "data" / "Chr19_chr20_gsm3271348_3271349_cached"


def load_atac(cache_dir: Path):
    with (cache_dir / "atac_raw_chr19_chr20_val7_val15_400bins_aligned.pkl").open("rb") as f:
        atac = np.asarray(pickle.load(f), dtype=np.float32)
    with (cache_dir / "sample_regions_chr19_chr20_2mb.pkl").open("rb") as f:
        regions = pickle.load(f).reset_index(drop=True)
    if atac.ndim != 3 or atac.shape[1:] != (400, 2):
        raise ValueError(f"Expected ATAC shape (N, 400, 2), got {atac.shape}")
    if len(regions) != len(atac):
        raise ValueError("ATAC and region row counts do not match")
    return atac, regions


def make_bin_coordinates(regions, n_bins: int) -> np.ndarray:
    """Return `(N, n_bins, 3)` object coordinates for the aligned bins."""
    coords = np.empty((len(regions), n_bins, 3), dtype=object)
    for row_idx, row in regions.iterrows():
        start = int(row["start_bp"])
        end = int(row["end_bp"])
        edges = np.linspace(start, end, n_bins + 1, dtype=np.int64)
        coords[row_idx, :, 0] = str(row["chrom"])
        coords[row_idx, :, 1] = edges[:-1]
        coords[row_idx, :, 2] = edges[1:]
    return coords


def build_vocab(coords: np.ndarray):
    """Build deterministic region IDs from the complete hg19 bin universe."""
    keys = {(str(c), int(s), int(e)) for c, s, e in coords.reshape(-1, 3)}
    ordered = sorted(keys, key=lambda x: (x[0], x[1], x[2]))
    return {key: idx + 1 for idx, key in enumerate(ordered)}, ordered


def tokenize(atac, coords, vocab, patch_size: int, threshold: float):
    n, bins, channels = atac.shape
    if bins % patch_size:
        raise ValueError("n_bins must be divisible by patch_size")
    n_patches = bins // patch_size
    region_ids = np.empty((n, n_patches), dtype=np.int64)
    signal = np.empty((n, n_patches, channels), dtype=np.float32)
    active = np.empty((n, n_patches), dtype=bool)
    for i in range(n):
        for patch in range(n_patches):
            left = patch * patch_size
            right = left + patch_size
            patch_coords = [tuple(x) for x in coords[i, left:right]]
            # The first bin is the canonical genomic region for this patch;
            # patch coordinates are also emitted for unambiguous decoding.
            region_ids[i, patch] = vocab[patch_coords[0]]
            signal[i, patch] = atac[i, left:right].mean(axis=0)
            active[i, patch] = np.any(atac[i, left:right] > threshold)
    return region_ids, signal, active


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    atac, regions = load_atac(args.cache_dir)
    n = len(atac) if args.limit is None else min(int(args.limit), len(atac))
    atac, regions = atac[:n], regions.iloc[:n].reset_index(drop=True)
    coords = make_bin_coordinates(regions, atac.shape[1])
    vocab, ordered = build_vocab(coords)
    region_ids, signal, active = tokenize(
        atac, coords, vocab, args.patch_size, args.threshold
    )

    patch_coords = np.empty((n, region_ids.shape[1], 3), dtype=object)
    for i in range(n):
        for j in range(region_ids.shape[1]):
            patch_coords[i, j] = coords[i, j * args.patch_size]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        region_ids=region_ids,
        accessibility=signal,
        active_mask=active,
        patch_coordinates=patch_coords,
        sample_id=np.arange(n, dtype=np.int64),
    )
    metadata = {
        "framework": "CLM-Access-inspired Run23 adapter",
        "assembly": "hg19",
        "source": str(args.cache_dir / "atac_raw_chr19_chr20_val7_val15_400bins_aligned.pkl"),
        "source_shape": [int(n), 400, 2],
        "n_bins": 400,
        "patch_size": args.patch_size,
        "n_patches": int(region_ids.shape[1]),
        "vocab_size": len(ordered) + 1,
        "channels": 2,
        "threshold": args.threshold,
        "token_semantics": "hg19 patch region ID; accessibility contains mean signal per channel",
        "single_cell_warning": "Rows are Run23 aligned genomic windows, not single cells.",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.save(args.output.with_suffix(".vocab.npy"), np.asarray(ordered, dtype="U64"))
    print(f"wrote {args.output}: {n} samples, {region_ids.shape[1]} patches, vocab={len(ordered) + 1}")


if __name__ == "__main__":
    main()

