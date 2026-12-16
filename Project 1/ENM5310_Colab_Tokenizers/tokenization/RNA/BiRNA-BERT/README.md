# BiRNA-BERT RNA schema

This directory defines the input/output contract for tokenizing sequences that
correspond to the RNA tracks used by `TMI_Copy/Run_23`.

The cached RNA file is a numeric track with shape `(60080, 400, 1)`, not an RNA
nucleotide sequence. It therefore cannot be passed directly to BiRNA-BERT. The
implementation can now obtain the aligned genomic sequence from the local hg19
one-hot reference at
`/vast/projects/vshenoy/lab/multimodal_genomics/GM12878_dipc/genome/hg19/hg19.h5`.
It decodes channels as A/C/G/T and converts T to U before tokenization.

## Input JSONL schema

Each line must contain:

```json
{"sample_id": 0, "chrom": "chr19", "start_bp": 2400000,
 "end_bp": 4400000, "sequence": "ACGU..."}
```

`sample_id` is the zero-based row index in the cache. The genomic coordinates
must exactly match that row. `sequence` is the nucleotide sequence to tokenize;
it is not inferred from the numeric RNA track.

## Output NPZ schema

The tokenizer writes `input_ids`, `attention_mask`, and `token_type_ids`, each
with shape `(N, L)`, plus `sample_id`, `chrom`, `start_bp`, and `end_bp`. The
arrays are padded to the longest sequence (or `--max-length`) and retain the
cache row identity for alignment with Run 23.

The default model/tokenizer are `Lancelot53/birnabert-2ep` and
`buetnlpbio/birna-tokenizer`, matching the upstream BiRNA-BERT example.

## Example

```bash
python birna_tokenize.py \
  --cache-dir /vast/projects/vshenoy/lab/multimodal_genomics/Three_Modalities_Implementation/Chr19_chr20_gsm3271348_3271349_cached \
  --from-hg19 --limit 1 \
  --output run23_rna_birna.npz
```

The hg19 HDF5 chromosome arrays use half-open cache intervals
`[start_bp, end_bp)`. Use `--limit` for a pilot run; a full cache row is a
2-Mb sequence and should not be expanded/tokenized casually.

The command validates the cache dimensions, row count, coordinates, duplicate
IDs, sequence alphabet, and tokenizer output before writing anything.
