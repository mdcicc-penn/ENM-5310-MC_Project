# CLM-Access-style ATAC tokenization

This adapter creates fixed genomic patch tokens from the Run 23 ATAC cache.
It uses the cache's hg19 coordinates as the region vocabulary, pools every
16 adjacent 5-kb bins into one patch, and preserves the two ATAC channels as
mean accessibility values. The default output has 25 patches per aligned
window.

Outputs include:

- `region_ids`: deterministic hg19 patch vocabulary IDs (`0` is reserved)
- `accessibility`: `(N, patches, 2)` pooled ATAC values
- `active_mask`: thresholded patch activity
- `patch_coordinates`: genomic coordinates for decoding
- `.vocab.npy` and `.json` metadata

This is CLM-Access-inspired preprocessing for the available windowed data.
The rows are not single cells, and the vocabulary is not interchangeable with
an external CLM-Access checkpoint's reference universe.

Pilot:

```bash
python clm_access_tokenize.py --limit 10 --output pilot.npz
```

Full aligned set:

```bash
sbatch job_tokenize_run23_clm_access.sh
```
