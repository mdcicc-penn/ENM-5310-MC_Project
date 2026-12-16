# ATAC2GRN-inspired ATAC tokenization

The referenced ATAC2GRN workflow calls open chromatin regions (OCRs) from
aligned ATAC/DNase reads, then searches OCRs for transcription-factor
footprints with Wellington or HINT. The Run23 cache contains 400-bin signal,
not FASTQ/BAM fragment alignments, so this implementation uses the available
signal to create OCR-like tokens and emits a clearly labeled footprint proxy.
It cannot reproduce Wellington/HINT footprints without fragment-level reads.

Each sample produces variable-length tokens containing:

- `ocr_token_ids`: coordinate-based hg19 OCR interval IDs
- `ocr_signal`: mean values for the two ATAC channels
- `footprint_proxy`: heuristic dip indicator within an OCR
- `ocr_coordinates`: chromosome/start/end for decoding

The default OCR stage selects the top 10% of bins by maximum channel signal
and stitches selected bins separated by at most one bin. These parameters can
be changed with `--peak-quantile`, `--max-gap-bins`, and
`--min-peak-size-bins`.

Pilot:

```bash
python atac2grn_tokenize.py --limit 10 --output pilot.npz
```

Full aligned set:

```bash
sbatch job_tokenize_run23_atac2grn.sh
```
