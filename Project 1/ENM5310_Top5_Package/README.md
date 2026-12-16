# ENM5310 Top Five CPU Smoke Run Package

Standalone copy of the modules needed to reproduce the five configurations listed in `results/TOP5_CPU_SMOKE_RUNS.md`.

## Contents

- Maskers: MAE, 4M target, scGPT-style attention, and STM selective masking.
- Encoder: MAE transformer encoder.
- Decoder: MMVAE transformer decoder (plus MAE decoder module for completeness).
- `controller/train_unified.py`: self-contained trainer; masker paths resolve inside this package.
- Top-five run provenance in `results/`.

The top-five configurations all use the MAE encoder and MMVAE decoder. Their tokenizers are labels in the run manifest; this package does not include tokenizer fitting or pretrained tokenizer weights. Supply prepared `rna`, `atac`, and/or `hic` arrays in an NPZ for real data, or omit `--data` for synthetic smoke input.

## Install

```bash
python -m pip install -r requirements.txt
```

PyTorch is required separately; install the build matching your CPU/CUDA runtime. NumPy and scikit-image are listed in requirements. The trainer can run without scikit-image, but SSIM will be omitted.

## Run one top-five configuration

From this directory:

```bash
python controller/train_unified.py \
  --rna-tokenizer rna --atac-tokenizer atacformer --hic-tokenizer hic_motif \
  --masker scgpt \
  --encoder pretraining/encoder/MAE/mae_encoder.py \
  --decoder pretraining/decoder/MMVAE/mmvae_transformer_decoder.py \
  --seed 42 --steps 10 --output outputs/top1
```

Choose the tokenizer and masker values from the table and set seed to 42 and steps to 10 for the reported smoke-run settings. Tokenizer flags are required by the trainer, even for modalities absent from a supplied NPZ. Outputs are written to the selected directory.

These CPU smoke losses are close and are not model-quality comparisons.
