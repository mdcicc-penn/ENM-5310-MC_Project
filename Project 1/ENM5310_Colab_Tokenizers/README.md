# ENM5310 Colab tokenizer export

Contains the project tokenizer implementations and their lightweight local assets/docs for RNA (BiRNA-BERT adapter, RnaTokenizer adapter, RoPE/PCA), ATAC (Atacformer, CLM-Access-style, ATAC2GRN-inspired), and Hi-C (k-mer, BPE, DNA motif) tokenization.

## Use

Extract this package alongside the ENM5310 Colab code and Run23 dataset packages. The full preprocessing orchestrator remains in `ENM5310_Colab/controller/prepare_tokenized_data.py`; this export contains tokenizer modules, not the trainer or source data. Run small pilots first and follow each tokenizer README for its CLI.

Common dependencies include `numpy`, `pandas`, `h5py`; selected adapters additionally require packages such as `tokenizers`, `transformers`, `torch`, `gtars`, or the relevant upstream model libraries. Install only what the selected tokenizer needs. Hosted Colab's preinstalled packages may vary.

## External data and limitations

The tokenizers expect the Run23 chr19/chr20 cache and hg19 coordinates. The RNA sequence-based tokenizers need an hg19 one-hot HDF5 reference; that reference is not included. Pretrained tokenizer/model assets may download at runtime and may require network access. `run23_hg19_universe.bed` is included for Atacformer and is tied to that tokenizer vocabulary. ATAC2GRN is explicitly an OCR/footprint proxy for the available windowed signal, not a reproduction of Wellington/HINT from fragment-level reads. See per-tokenizer READMEs for schemas and limitations.

Cluster submission scripts, logs, generated NPZ outputs, and caches are omitted.
