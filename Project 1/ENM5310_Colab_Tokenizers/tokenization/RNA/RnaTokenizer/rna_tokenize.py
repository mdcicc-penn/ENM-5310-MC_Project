#!/usr/bin/env python3
"""Stream Run 23-aligned hg19 windows through multimolecule.RnaTokenizer."""

from __future__ import annotations

import argparse
import importlib.util
import pickle
from pathlib import Path
import sys
import types

import numpy as np

DATASET_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "ENM5310_Colab_Dataset").is_dir()
)
DEFAULT_CACHE = DATASET_ROOT / "ENM5310_Colab_Dataset" / "data" / "Chr19_chr20_gsm3271348_3271349_cached"
DEFAULT_HG19 = Path(
    DATASET_ROOT / "ENM5310_Colab_Dataset" / "hg19.h5"
)


def load_regions(cache_dir: Path):
    with (cache_dir / "rnaseq_raw_chr19_chr20_400bins_aligned.pkl").open("rb") as f:
        rna = np.asarray(pickle.load(f))
    with (cache_dir / "sample_regions_chr19_chr20_2mb.pkl").open("rb") as f:
        regions = pickle.load(f).reset_index(drop=True)
    if rna.shape != (len(regions), 400, 1):
        raise ValueError(f"Expected RNA shape (N, 400, 1), got {rna.shape}")
    for key in ("chrom", "start_bp", "end_bp"):
        if key not in regions.columns:
            raise ValueError(f"Missing region column {key!r}")
    return regions


def decode_rna(genome, chrom: str, start: int, end: int) -> str:
    genome_chrom = chrom if chrom in genome else chrom.removeprefix("chr")
    if genome_chrom not in genome:
        raise KeyError(f"Chromosome {chrom!r} is absent from the hg19 HDF5")
    one_hot = np.asarray(genome[genome_chrom][start:end], dtype=np.bool_)
    if one_hot.shape != (end - start, 4):
        raise ValueError(f"Reference interval returned unexpected shape {one_hot.shape}")
    bases = np.asarray(list("ACGT"))
    valid = one_hot.sum(axis=1) == 1
    chars = np.full(end - start, "N", dtype="U1")
    chars[valid] = bases[one_hot[valid].argmax(axis=1)]
    return "".join(chars).replace("T", "U")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--hg19-h5", type=Path, default=DEFAULT_HG19)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="multimolecule/rnabert")
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    if args.batch_size < 1 or args.max_length < 1:
        raise ValueError("batch-size and max-length must be positive")

    # The top-level MultiMolecule package eagerly imports every model, some of
    # which require a newer Transformers API than this tokenizer does. Load
    # its tokenizer subpackage directly to avoid those unrelated model imports.
    package_spec = importlib.util.find_spec("multimolecule")
    if package_spec is None or not package_spec.submodule_search_locations:
        raise ImportError("MultiMolecule is not installed")
    package = types.ModuleType("multimolecule")
    package.__path__ = list(package_spec.submodule_search_locations)
    sys.modules.setdefault("multimolecule", package)
    from multimolecule.tokenisers.rna.tokenization_rna import RnaTokenizer

    regions = load_regions(args.cache_dir)
    n = len(regions) if args.limit is None else min(args.limit, len(regions))
    # This model card serializes ``extra_special_tokens`` as a legacy list;
    # Transformers 4.57 expects the field to be a mapping. The tokenizer's
    # built-in alphabet already defines these tokens, so pass an empty mapping.
    tokenizer = RnaTokenizer.from_pretrained(
        args.model, replace_T_with_U=True, extra_special_tokens={}
    )

    import h5py

    batches = []
    with h5py.File(args.hg19_h5, "r") as genome:
        for first in range(0, n, args.batch_size):
            last = min(first + args.batch_size, n)
            sequences = []
            for idx in range(first, last):
                row = regions.iloc[idx]
                sequences.append(decode_rna(genome, str(row.chrom), int(row.start_bp), int(row.end_bp)))
            encoded = tokenizer(
                sequences,
                padding="max_length",
                truncation=True,
                max_length=args.max_length,
                return_tensors="np",
            )
            batches.append({key: np.asarray(value, dtype=np.int64) for key, value in encoded.items()})
            print(f"processed {last}/{n}", flush=True)

    token_arrays = {
        key: np.concatenate([batch[key] for batch in batches], axis=0)
        for key in batches[0]
    }
    selected = regions.iloc[:n]
    output = {
        **token_arrays,
        "sample_id": np.arange(n, dtype=np.int64),
        "chrom": selected["chrom"].to_numpy(dtype="U8"),
        "start_bp": selected["start_bp"].to_numpy(dtype=np.int64),
        "end_bp": selected["end_bp"].to_numpy(dtype=np.int64),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    print(f"wrote {args.output}: {n} records x {args.max_length} tokens")


if __name__ == "__main__":
    main()

