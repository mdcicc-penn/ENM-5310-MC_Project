#!/usr/bin/env python3
"""Tokenize cache-aligned RNA nucleotide sequences with BiRNA-BERT.

Numeric RNA expression tracks are deliberately kept as metadata only: they
are not valid input to a nucleotide language-model tokenizer.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np


DATASET_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "ENM5310_Colab_Dataset").is_dir()
)
DEFAULT_CACHE = DATASET_ROOT / "ENM5310_Colab_Dataset" / "data" / "Chr19_chr20_gsm3271348_3271349_cached"
DEFAULT_HG19 = Path(
    DATASET_ROOT / "ENM5310_Colab_Dataset" / "hg19.h5"
)
DNA_RE = re.compile(r"^[ACGTUN]+$", re.IGNORECASE)


def load_cache(cache_dir: Path):
    with (cache_dir / "rnaseq_raw_chr19_chr20_400bins_aligned.pkl").open("rb") as f:
        rna = np.asarray(pickle.load(f))
    with (cache_dir / "sample_regions_chr19_chr20_2mb.pkl").open("rb") as f:
        regions = pickle.load(f).reset_index(drop=True)
    if rna.ndim != 3 or rna.shape[1:] != (400, 1):
        raise ValueError(f"Expected RNA shape (N, 400, 1), got {rna.shape}")
    if len(regions) != rna.shape[0]:
        raise ValueError(f"RNA rows ({len(rna)}) != region rows ({len(regions)})")
    required = {"chrom", "start_bp", "end_bp"}
    if not required.issubset(regions.columns):
        raise ValueError(f"Region table must contain {sorted(required)}")
    return rna, regions


def read_records(path: Path, regions) -> list[dict]:
    records = []
    seen = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
            for key in ("sample_id", "chrom", "start_bp", "end_bp", "sequence"):
                if key not in rec:
                    raise ValueError(f"{path}:{line_no}: missing {key!r}")
            idx = int(rec["sample_id"])
            if idx < 0 or idx >= len(regions):
                raise ValueError(f"{path}:{line_no}: sample_id {idx} is out of range")
            if idx in seen:
                raise ValueError(f"{path}:{line_no}: duplicate sample_id {idx}")
            row = regions.iloc[idx]
            for key in ("chrom", "start_bp", "end_bp"):
                expected = row[key]
                actual = rec[key]
                if key != "chrom":
                    actual, expected = int(actual), int(expected)
                if actual != expected:
                    raise ValueError(
                        f"{path}:{line_no}: {key} does not match cache row {idx} "
                        f"({actual!r} != {expected!r})"
                    )
            seq = str(rec["sequence"]).replace(" ", "").replace("\n", "").upper()
            if not seq or not DNA_RE.fullmatch(seq):
                raise ValueError(f"{path}:{line_no}: sequence contains non-nucleotide symbols")
            rec["sample_id"] = idx
            rec["sequence"] = seq
            records.append(rec)
            seen.add(idx)
    if not records:
        raise ValueError("No sequence records were supplied")
    return records


def records_from_hg19(cache_dir: Path, hg19_path: Path, regions, limit: int | None):
    """Build BiRNA-BERT records from cache coordinates and hg19 one-hot DNA.

    The HDF5 file stores chromosomes as (length, 4) boolean one-hot arrays in
    A/C/G/T order. Cache coordinates are interpreted as half-open [start, end)
    intervals. RNA conversion is performed by replacing T with U.
    """
    try:
        import h5py
    except ImportError as e:
        raise RuntimeError("--from-hg19 requires h5py") from e

    n = len(regions) if limit is None else min(int(limit), len(regions))
    records = []
    with h5py.File(hg19_path, "r") as genome:
        for idx in range(n):
            row = regions.iloc[idx]
            chrom = str(row["chrom"])
            start, end = int(row["start_bp"]), int(row["end_bp"])
            # The cache uses ``chr19``; hg19.h5 stores the same chromosome as ``19``.
            genome_chrom = chrom if chrom in genome else chrom.removeprefix("chr")
            if genome_chrom not in genome:
                raise KeyError(f"Chromosome {chrom!r} is absent from {hg19_path}")
            one_hot = np.asarray(genome[genome_chrom][start:end], dtype=np.bool_)
            if one_hot.shape != (end - start, 4):
                raise ValueError(
                    f"{chrom}:{start}-{end} returned {one_hot.shape}; "
                    "check cache/reference coordinate conventions"
                )
            valid = one_hot.sum(axis=1) == 1
            if not np.all(valid):
                # BiRNA-BERT accepts N; preserve ambiguous/non-one-hot bases.
                sequence = np.full(one_hot.shape[0], "N", dtype="U1")
                sequence[valid] = np.asarray(list("ACGT"))[one_hot[valid].argmax(axis=1)]
                sequence = "".join(sequence)
            else:
                sequence = "".join(np.asarray(list("ACGT"))[one_hot.argmax(axis=1)])
            records.append({
                "sample_id": idx,
                "chrom": chrom,
                "start_bp": start,
                "end_bp": end,
                "sequence": sequence.replace("T", "U"),
            })
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--sequences", type=Path, help="cache-aligned JSONL")
    source.add_argument("--from-hg19", action="store_true", help="decode sequences from local hg19.h5")
    p.add_argument("--hg19-h5", type=Path, default=DEFAULT_HG19)
    p.add_argument("--limit", type=int, default=None, help="number of cache rows when using --from-hg19")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Lancelot53/birnabert-2ep")
    p.add_argument("--tokenizer", default="buetnlpbio/birna-tokenizer")
    p.add_argument("--max-length", type=int, default=None)
    args = p.parse_args()

    _, regions = load_cache(args.cache_dir)
    if args.from_hg19:
        records = records_from_hg19(args.cache_dir, args.hg19_h5, regions, args.limit)
    else:
        records = read_records(args.sequences, regions)

    from transformers import AutoTokenizer

    # Hugging Face reads HF_TOKEN from the environment, but passing it
    # explicitly also works reliably across batch-job environments. Never log
    # the token or include it in the output metadata.
    hf_token = os.environ.get("HF_TOKEN") or None
    tokenizer_kwargs = {"token": hf_token} if hf_token else {}
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, **tokenizer_kwargs)
    encoded = tokenizer(
        [r["sequence"] for r in records],
        padding=True,
        truncation=args.max_length is not None,
        max_length=args.max_length,
        return_tensors="np",
    )
    arrays = {k: np.asarray(v, dtype=np.int64) for k, v in encoded.items()}
    n, length = arrays["input_ids"].shape
    if n != len(records):
        raise RuntimeError("Tokenizer output count does not match input count")
    out = {
        **arrays,
        "sample_id": np.asarray([r["sample_id"] for r in records], dtype=np.int64),
        "chrom": np.asarray([r["chrom"] for r in records], dtype="U8"),
        "start_bp": np.asarray([r["start_bp"] for r in records], dtype=np.int64),
        "end_bp": np.asarray([r["end_bp"] for r in records], dtype=np.int64),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **out)
    print(f"wrote {args.output}: {n} records x {length} tokens")


if __name__ == "__main__":
    main()

