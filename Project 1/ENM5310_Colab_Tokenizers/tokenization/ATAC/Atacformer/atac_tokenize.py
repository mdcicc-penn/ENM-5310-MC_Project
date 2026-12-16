#!/usr/bin/env python3
"""Tokenize Run 23-aligned ATAC coverage into Atacformer region IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import tempfile
from pathlib import Path

import numpy as np

DATASET_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "ENM5310_Colab_Dataset").is_dir()
)
DEFAULT_CACHE = DATASET_ROOT / "ENM5310_Colab_Dataset" / "data" / "Chr19_chr20_gsm3271348_3271349_cached"
DEFAULT_UNIVERSE = Path(__file__).resolve().parent / "hg19_training/run23_hg19_universe.bed"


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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE,
                   help="BED universe used to assign Atacformer token IDs (hg19 for Run 23)")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=8192)
    args = p.parse_args()

    from gtars.models import RegionSet
    from gtars.tokenizers import Tokenizer

    if not args.universe.is_file() or args.universe.stat().st_size == 0:
        raise FileNotFoundError(f"Atacformer universe BED is missing or empty: {args.universe}")

    atac, regions = load_atac(args.cache_dir)
    n = len(atac) if args.limit is None else min(int(args.limit), len(atac))
    # Construct the token vocabulary from the Run 23 hg19 universe rather than
    # from a pretrained hg38 model universe.
    tokenizer = Tokenizer.from_bed(str(args.universe))
    token_lists = []

    # Run 23 windows are 2 Mb divided into 400 5-kb bins. Atacformer expects
    # genomic intervals, so every bin passing the accessibility threshold is
    # represented as a BED interval and mapped into the model universe.
    with tempfile.NamedTemporaryFile(mode="w", suffix=".bed", delete=True) as bed:
        for idx in range(n):
            row = regions.iloc[idx]
            chrom = str(row["chrom"])
            start = int(row["start_bp"])
            end = int(row["end_bp"])
            bin_size = (end - start) // atac.shape[1]
            active = np.any(atac[idx] > args.threshold, axis=1)
            bed.seek(0)
            bed.truncate(0)
            for bin_idx in np.flatnonzero(active):
                left = start + int(bin_idx) * bin_size
                right = left + bin_size
                bed.write(f"{chrom}\t{left}\t{right}\n")
            bed.flush()
            if active.any():
                region_set = RegionSet(bed.name)
                encoded = tokenizer(region_set)
                ids = np.asarray(encoded["input_ids"], dtype=np.int64).reshape(-1)
                ids = ids[: args.max_tokens]
            else:
                ids = np.empty(0, dtype=np.int64)
            token_lists.append(ids)
            if (idx + 1) % 100 == 0 or idx + 1 == n:
                print(f"processed {idx + 1}/{n}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        input_ids=np.asarray(token_lists, dtype=object),
        sample_id=np.arange(n, dtype=np.int64),
        chrom=regions.iloc[:n]["chrom"].to_numpy(dtype="U8"),
        start_bp=regions.iloc[:n]["start_bp"].to_numpy(dtype=np.int64),
        end_bp=regions.iloc[:n]["end_bp"].to_numpy(dtype=np.int64),
    )
    metadata = {
        "universe": str(args.universe.resolve()),
        "universe_sha256": hashlib.sha256(args.universe.read_bytes()).hexdigest(),
        "vocab_size": int(tokenizer.vocab_size),
        "source": str(args.cache_dir / "atac_raw_chr19_chr20_val7_val15_400bins_aligned.pkl"),
        "regions": str(args.cache_dir / "sample_regions_chr19_chr20_2mb.pkl"),
        "source_shape": [int(n), 400, 2],
        "threshold": args.threshold,
        "bin_size_bp": 5000,
        "max_tokens": args.max_tokens,
        "assembly": "hg19",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {args.output}: {n} samples")


if __name__ == "__main__":
    main()

