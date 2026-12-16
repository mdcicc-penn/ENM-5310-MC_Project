# Run 23 RNA tokenization with `RnaTokenizer`

This pipeline tokenizes the full RNA-aligned Run 23 set using
`multimolecule.RnaTokenizer` and the `multimolecule/rnabert` pretrained
tokenizer. It reads the 60,080 cache regions, decodes the corresponding hg19
one-hot reference intervals, converts DNA `T` to RNA `U`, and streams the
windows in batches.

The RNA signal cache remains the alignment source:

```text
rnaseq_raw_chr19_chr20_400bins_aligned.pkl  # (60080, 400, 1)
sample_regions_chr19_chr20_2mb.pkl          # chrom/start/end
```

Output fields are `input_ids`, `attention_mask`, tokenizer-dependent optional
fields, and `sample_id`, `chrom`, `start_bp`, and `end_bp`.

Pilot:

```bash
python rna_tokenize.py --limit 1 --output pilot.npz
```

Full Slurm run:

```bash
sbatch job_tokenize_run23_rna_tokenizer.sh
```
