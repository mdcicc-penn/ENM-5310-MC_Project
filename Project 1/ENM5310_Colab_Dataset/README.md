# ENM5310 Run23 Colab dataset package

This contains the source cache used by the project's production/full-run tokenization path (not the synthetic tensors used by the 10-step CPU smoke runs). It includes aligned chr19/chr20 RNA-seq and ATAC arrays, Hi-C coordinates, sample genomic regions, and the Enformer index/catalog metadata.

## Files and integrity

See `MANIFEST.json` for byte sizes and SHA-256 digests. The data are copied from the Run23 source cache configured as `DEFAULT_CACHE` in `controller/prepare_tokenized_data.py`.

## Use with the ENM5310 Colab code package

1. Upload/extract `ENM5310_Colab.zip` and this dataset zip in the same Colab session.
2. Set the cache path to `ENM5310_Colab_Dataset/data/Chr19_chr20_gsm3271348_3271349_cached`.
3. Use the included project's `controller/prepare_tokenized_data.py` to create aligned `rna`, `atac`, and `hic` NPZ inputs, choosing a tokenizer per modality. Point `--cache-dir` at that folder and provide a writable `--cache-root`.
4. For Atacformer, use the matching `run23_hg19_universe.bed` from the code package; its digest is recorded in tokenization metadata.

The source cache alone does not include model weights, the hg19 HDF5 reference needed by BiRNA, or all optional tokenizer-specific external tools. The `.pkl` files are Python pickle artifacts and should only be loaded from this trusted project package. For quick Colab demonstrations use small row counts; full-size tokenization/training can exceed a hosted runtime's storage, memory, or time limits. Keep a held-out split at the sample/region level for evaluation.
