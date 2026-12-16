#!/usr/bin/env python3
"""ATAC2GRN-inspired tokenizer for the aligned Run 23 ATAC tracks.

The ATAC2GRN paper's pipeline calls open-chromatin regions (OCRs) from read
alignments and then searches those OCRs for TF footprints.  Run23 contains
windowed signal rather than FASTQ/BAM files, so this adapter implements the
OCR stage from the available signal and emits OCR/footprint-proxy tokens. It
does not claim to reproduce HINT or Wellington without fragment-level reads.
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


def find_ocr(signal: np.ndarray, quantile: float, max_gap_bins: int, min_size: int):
    """Call and stitch OCR-like intervals from binned accessibility signal."""
    score = np.max(signal, axis=1)
    cutoff = float(np.quantile(score, quantile)) if np.any(score > 0) else 0.0
    selected = score >= cutoff
    intervals = []
    start = None
    last = None
    for idx in np.flatnonzero(selected):
        idx = int(idx)
        if start is None:
            start = last = idx
        elif idx - last - 1 <= max_gap_bins:
            last = idx
        else:
            if last - start + 1 >= min_size:
                intervals.append((start, last + 1))
            start = last = idx
    if start is not None and last - start + 1 >= min_size:
        intervals.append((start, last + 1))
    return intervals, score, cutoff


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--peak-quantile", type=float, default=0.90)
    parser.add_argument("--max-gap-bins", type=int, default=1)
    parser.add_argument("--min-peak-size-bins", type=int, default=1)
    args = parser.parse_args()
    if not 0.0 <= args.peak_quantile <= 1.0:
        parser.error("--peak-quantile must be between 0 and 1")

    atac, regions = load_atac(args.cache_dir)
    n = len(atac) if args.limit is None else min(int(args.limit), len(atac))
    atac, regions = atac[:n], regions.iloc[:n].reset_index(drop=True)

    # Variable-length OCR tokens, analogous to a peak/OCR vocabulary. Token 0
    # is padding; each token is a deterministic coordinate within hg19.
    token_lists, signal_lists, footprint_lists, coord_lists = [], [], [], []
    for i in range(n):
        row = regions.iloc[i]
        start_bp, end_bp = int(row["start_bp"]), int(row["end_bp"])
        bin_edges = np.linspace(start_bp, end_bp, atac.shape[1] + 1, dtype=np.int64)
        intervals, score, cutoff = find_ocr(
            atac[i], args.peak_quantile, args.max_gap_bins, args.min_peak_size_bins
        )
        ids, values, footprints, coordinates = [], [], [], []
        for left_bin, right_bin in intervals:
            left, right = int(bin_edges[left_bin]), int(bin_edges[right_bin])
            values.append(atac[i, left_bin:right_bin].mean(axis=0))
            # A footprint proxy marks locally protected dips inside an OCR.
            # Fragment-level Wellington/HINT cannot be recovered from coverage.
            local = score[left_bin:right_bin]
            dip = float(np.min(local)) if len(local) else 0.0
            footprints.append(bool(dip < cutoff * 0.5 and len(local) >= 3))
            coordinates.append((str(row["chrom"]), left, right))
            ids.append(f"{row['chrom']}:{left}-{right}")
        token_lists.append(np.asarray(ids, dtype="U64"))
        signal_lists.append(np.asarray(values, dtype=np.float32).reshape(-1, 2))
        footprint_lists.append(np.asarray(footprints, dtype=bool))
        coord_lists.append(np.asarray(coordinates, dtype="U64").reshape(-1, 3))
        if (i + 1) % 1000 == 0 or i + 1 == n:
            print(f"processed {i + 1}/{n}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        ocr_token_ids=np.asarray(token_lists, dtype=object),
        ocr_signal=np.asarray(signal_lists, dtype=object),
        footprint_proxy=np.asarray(footprint_lists, dtype=object),
        ocr_coordinates=np.asarray(coord_lists, dtype=object),
        sample_id=np.arange(n, dtype=np.int64),
    )
    metadata = {
        "framework": "ATAC2GRN-inspired OCR tokenizer",
        "assembly": "hg19",
        "source": str(args.cache_dir / "atac_raw_chr19_chr20_val7_val15_400bins_aligned.pkl"),
        "source_shape": [int(n), 400, 2],
        "peak_quantile": args.peak_quantile,
        "max_gap_bins": args.max_gap_bins,
        "min_peak_size_bins": args.min_peak_size_bins,
        "token_semantics": "signal-derived open-chromatin region (OCR) interval",
        "footprint_note": "footprint_proxy is heuristic; HINT/Wellington require fragment-level aligned reads",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {args.output}: {n} samples")


if __name__ == "__main__":
    main()

