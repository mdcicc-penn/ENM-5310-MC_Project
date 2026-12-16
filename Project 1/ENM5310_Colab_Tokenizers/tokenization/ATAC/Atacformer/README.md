# Atacformer tokenization for Run 23 ATAC

Atacformer tokenizes genomic intervals into integer IDs from a model-specific
region universe. It does not tokenize numeric coverage vectors directly. This
adapter converts each Run 23 ATAC sample (`400` bins × `2` channels) into the
union of active 5-kb genomic intervals, then maps those intervals through the
Atacformer tokenizer.

Run 23 coordinates use hg19. The production adapter maps intervals through
`hg19_training/run23_hg19_universe.bed`, a vocabulary built from the union of
active Run 23 5-kb bins. Its artifact metadata records the universe path and
SHA-256 digest. Build the universe before launching tokenization:

```bash
python build_hg19_universe.py --output hg19_training/run23_hg19_universe.bed
```

Pilot:

```bash
python atac_tokenize.py --limit 10 --output pilot.npz
```

Full set:

```bash
sbatch job_tokenize_run23_atacformer.sh
```
