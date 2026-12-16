#!/usr/bin/env python3
"""RoPE-inspired robust-Poisson PCA tokenizer for the Run 23 RNA tracks.

RoPE itself is a differential-expression method and requires a design matrix.
The Run 23 cache has no DE design, so this implementation uses its compatible
working-model idea: estimate per-bin Poisson mean/variance from all aligned
samples, robustly stabilize the log1p signal, then use PCA scores as tokens.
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


def load_inputs(cache_dir: Path):
    with (cache_dir / "rnaseq_raw_chr19_chr20_400bins_aligned.pkl").open("rb") as f:
        rna = np.asarray(pickle.load(f), dtype=np.float64)
    with (cache_dir / "sample_regions_chr19_chr20_2mb.pkl").open("rb") as f:
        regions = pickle.load(f).reset_index(drop=True)
    if rna.ndim != 3 or rna.shape[1:] != (400, 1):
        raise ValueError(f"Expected RNA shape (N, 400, 1), got {rna.shape}")
    if len(regions) != rna.shape[0]:
        raise ValueError("RNA and region row counts do not match")
    return np.maximum(rna[:, :, 0], 0.0), regions


def rope_stabilize(x: np.ndarray):
    """Return robust Poisson working-model residuals and fitted statistics.

    The variance floor uses max(empirical variance, Poisson mean), preventing
    high-dispersion bins from dominating PCA, analogous to RoPE's robust
    correction for misspecified mean-variance relationships.
    """
    log_x = np.log1p(x)
    mean = x.mean(axis=0)
    variance = x.var(axis=0, ddof=1)
    robust_variance = np.maximum(variance, mean) + 1e-8
    centered = log_x - log_x.mean(axis=0)
    residuals = centered / np.sqrt(robust_variance)[None, :]
    return residuals, mean, variance, robust_variance


def pca_fit_transform(x: np.ndarray, components: int):
    mean = x.mean(axis=0)
    centered = x - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(int(components), vt.shape[0])
    scores = centered @ vt[:k].T
    explained = (singular_values[:k] ** 2) / max(np.sum(singular_values**2), 1e-12)
    return scores.astype(np.float32), vt[:k].astype(np.float32), mean.astype(np.float32), explained.astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--components", type=int, default=32)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    if args.components < 1:
        raise ValueError("components must be positive")

    rna, regions = load_inputs(args.cache_dir)
    n = len(rna) if args.limit is None else min(int(args.limit), len(rna))
    rna = rna[:n]
    regions = regions.iloc[:n]
    stabilized, mean, variance, robust_variance = rope_stabilize(rna)
    tokens, loadings, pca_mean, explained = pca_fit_transform(stabilized, args.components)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        rope_pca_tokens=tokens,
        pca_loadings=loadings,
        pca_mean=pca_mean,
        bin_mean=mean.astype(np.float32),
        bin_variance=variance.astype(np.float32),
        robust_variance=robust_variance.astype(np.float32),
        explained_variance_ratio=explained,
        sample_id=np.arange(n, dtype=np.int64),
        chrom=regions["chrom"].to_numpy(dtype="U8"),
        start_bp=regions["start_bp"].to_numpy(dtype=np.int64),
        end_bp=regions["end_bp"].to_numpy(dtype=np.int64),
    )
    metadata = {
        "method": "RoPE-inspired robust-Poisson variance stabilization + PCA",
        "source_shape": [int(n), 400, 1],
        "components": int(tokens.shape[1]),
        "explained_variance_sum": float(explained.sum()),
        "input": str(args.cache_dir / "rnaseq_raw_chr19_chr20_400bins_aligned.pkl"),
        "alignment": str(args.cache_dir / "sample_regions_chr19_chr20_2mb.pkl"),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"wrote {args.output}: {n} samples x {tokens.shape[1]} PCA tokens")


if __name__ == "__main__":
    main()

