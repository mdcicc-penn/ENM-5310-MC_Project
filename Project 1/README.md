# ENM 5310: Multimodal Genomics Project

This folder contains code and data supporting the ENM 5310 paper, *Combinatorial Variational Autoencoder Sweep: Identification of Model Component Versatility*. The paper studies modular combinations of genomics tokenizers, maskers, encoders, and decoders, with RNA, ATAC, and Hi-C as modalities. It reports a broad, shallow component sweep and a longer follow-up run.

The repository is organized into four parts:

- **`ENM5310_Colab`** contains the end-to-end Colab training workflow, masking and model modules, and the controller that prepares aligned tokenized inputs.
- **`ENM5310_Colab_Tokenizers`** contains the RNA, ATAC, and Hi-C tokenizer implementations used by that preparation controller.
- **`ENM5310_Colab_Dataset`** contains the Run23 chr19/chr20 cache and hg19 HDF5 reference used by tokenization.
- **`ENM5310_Top5_Package`** is a standalone trainer and model/masking package for the five recorded CPU smoke configurations.

The code supports preprocessing genomic modalities into aligned arrays and training masked multimodal reconstruction models. The Top5 runs are short smoke runs for checking that configurations execute; their losses are not model-quality comparisons. Tokenizer adapters and input data also have external dependencies and biological scope limits described below and in their local READMEs.

## How this repository relates to the paper

The paper's combinatorial experiment evaluates 972 component permutations across three seeds for 10 optimizer steps each, using 64 genomically aligned windows split into train, validation, and test portions. Those windows overlap, so the paper treats the measurements as a diagnostic probe rather than an independent-region benchmark. The paper reports that MMVAE decoders often ranked well in this shallow sweep, while a 100-epoch follow-up on 10,000 samples showed near-zero reconstruction consistent with trivial-solution or posterior collapse. The short-run ranking therefore should not be read as evidence of successful long-run generation.

The folders here provide related model components, tokenizer adapters, dataset assets, and smoke-run workflows; they do not by themselves reproduce every experiment and evaluation in the paper. In particular, the standalone Top5 package runs 10-step smoke configurations, while the Colab notebooks provide a bounded training path. The full paper's 972-permutation evaluator, all downstream task heads and metrics, exact training environment, and every upstream pretrained asset are not packaged as a single turnkey reproduction. Use the paper for the reported experimental protocol and findings, and the local package READMEs and commands for the workflows this repository actually includes.

## Quick start: Colab workflow

The full workflow targets Google Colab/Linux. Put `ENM5310_Colab`, `ENM5310_Colab_Tokenizers`, and `ENM5310_Colab_Dataset` beside one another in the same Drive folder. The scripts locate the bundled cache and `hg19.h5` by searching parent folders for `ENM5310_Colab_Dataset`.

1. Open `ENM5310_Colab/ENM5310_Colab_RunAll.ipynb` in Colab and run its setup cells. It installs the requirements, prepares a bounded run dataset from `data/tokenized.npz`, and launches the configurations listed in the notebook. The notebook currently lists one configuration by default; edit its `CONFIGS` cell to add others. It expects the project folder under `My Drive/ENM 5310/ENM5310_Colab`; edit `PROJECT_PATH` in its first setup cell if your Drive layout differs.
2. To create tokenized training data from the bundled source cache, first install requirements in `ENM5310_Colab/requirements.txt` and the optional dependencies for the selected tokenizers. From the `ENM5310_Colab` directory, run:

   ```bash
   python controller/prepare_tokenized_data.py \
     --rna-tokenizer birna --atac-tokenizer atacformer --hic-tokenizer hic_bpe \
     --rows 100 --length 400 \
     --cache-root data/tokenized_cache \
     --output data/tokenized.npz
   ```

   The default cache is `../ENM5310_Colab_Dataset/data/Chr19_chr20_gsm3271348_3271349_cached`. Override it with `--cache-dir` if the dataset is stored elsewhere. The RNA sequence tokenizer also reads `../ENM5310_Colab_Dataset/hg19.h5`. Some upstream models/packages may need network access or credentials. Begin with a small `--rows` value.
3. In Colab, the Run All notebook expects `ENM5310_Colab/data/tokenized.npz`, then copies up to 10,000 rows to a run-specific file and trains the listed configurations. Save `outputs/` to Drive if you need to keep results between sessions.

`prepare_tokenized_data.py` uses `fcntl` file locking and is intended for Linux/Colab. A plain Windows Python environment will need a compatible lock implementation before running that orchestrator. All tokenizer scripts can also be invoked individually; see their CLI arguments with `python path/to/script.py --help` where supported. Most require an explicit `--output` and accept `--cache-dir`.

## Quick start: standalone Top5 smoke run

From `ENM5310_Top5_Package`:

```bash
python -m pip install -r requirements.txt
python controller/train_unified.py \
  --rna-tokenizer rna --atac-tokenizer atacformer --hic-tokenizer hic_motif \
  --masker scgpt \
  --encoder pretraining/encoder/MAE/mae_encoder.py \
  --decoder pretraining/decoder/MMVAE/mmvae_transformer_decoder.py \
  --seed 42 --steps 10 --output outputs/top1
```

Install a PyTorch build compatible with your CPU/CUDA setup separately. Omit `--data` for deterministic synthetic smoke input. For real inputs, pass `--data path/to/input.npz`; it must contain one or more aligned arrays named `rna`, `atac`, and/or `hic`. `--rna-tokenizer`, `--atac-tokenizer`, and `--hic-tokenizer` are required labels in the run manifest even when a modality is absent from the NPZ. See `ENM5310_Top5_Package/README.md` for the five run configurations and result provenance.

## Code and notebook reference

### `ENM5310_Colab`

| File | Purpose |
|---|---|
| `ENM5310_Colab.ipynb` | Exploratory Colab notebook with model/data experiments and historical workflow cells. Prefer Run All for the current guided training path. |
| `ENM5310_Colab_RunAll.ipynb` | Guided setup, dependency installation, input preparation from an existing tokenized NPZ, training sweep, and results summary. |
| `delta_ssim_factor_effects_colab.ipynb` | Colab notebook for analyzing how delta SSIM varies with experimental factors; kept with the Colab workflow notebooks. |
| `controller/prepare_tokenized_data.py` | Selects one tokenizer per modality, invokes scripts in the sibling `ENM5310_Colab_Tokenizers`, caches intermediate token arrays, aligns/pads rows, and writes an NPZ plus provenance JSON. |
| `controller/train_unified.py` | Main configurable trainer. Loads real NPZ arrays or creates synthetic smoke data, dynamically loads the selected encoder/decoder/masker, trains, and writes checkpoints and metrics. |
| `controller/train_unified_log1p.py` | Trainer variant that applies log1p to valid nonnegative continuous regression targets and reverses the transform for reported predictions. Integer token IDs remain categorical. |
| `pretraining/encoder/MAE/mae_encoder.py` | Multimodal transformer encoder used by the MAE training configurations. |
| `pretraining/decoder/MAE/mae_decoder.py` | MAE reconstruction decoder with modality-specific output heads. |
| `pretraining/decoder/MMVAE/mmvae_transformer_decoder.py` | Transformer decoder for the MMVAE-style reconstruction path. |
| `masking/4M_target/target_masker.py` | Masks modality targets using the 4M-style target selection interface. |
| `masking/MAE_patching/mask_tokens.py` | Selects and masks token positions for MAE reconstruction. |
| `masking/scGPT_attention_masker.py` | Applies attention-informed masking in an scGPT-style interface. |
| `masking/scGPT_attention/attention_masker.py` | Attention-score based masking helper used by the scGPT-style path. |
| `masking/selective_masker.py` | Selective masking driven by supplied scores or selection criteria. |

### `ENM5310_Colab_Tokenizers`

| File | Purpose |
|---|---|
| `tokenization/RNA/BiRNA-BERT/birna_tokenize.py` | Builds RNA sequence tokens from aligned genomic windows using the BiRNA-BERT adapter; can decode sequence from the bundled hg19 HDF5 reference. |
| `tokenization/RNA/RnaTokenizer/rna_tokenize.py` | Produces RNA tokens with the RnaTokenizer adapter from reference sequences aligned to the cache regions. |
| `tokenization/RNA/RoPE-based/rope_pca_tokenize.py` | Creates PCA/RoPE-style RNA feature tokens from cached RNA signal. |
| `tokenization/ATAC/Atacformer/atac_tokenize.py` | Maps cached ATAC windows into IDs from the supplied Atacformer genomic universe. |
| `tokenization/ATAC/Atacformer/build_hg19_universe.py` | Builds a BED universe of genomic intervals from cached ATAC signal and aligned regions. |
| `tokenization/ATAC/Atacformer/prepare_hg19_training_data.py` | Prepares interval-based training examples for fitting an Atacformer tokenizer. |
| `tokenization/ATAC/Atacformer/train_hg19_atacformer.py` | Trains the Hugging Face tokenizer/model component for Atacformer from prepared data. |
| `tokenization/ATAC/ATAC2GRN-based/atac2grn_tokenize.py` | Converts windowed ATAC signal into an ATAC2GRN-inspired OCR/footprint token representation; it is a proxy, not the original fragment-level pipeline. |
| `tokenization/ATAC/CLM-Access/clm_access_tokenize.py` | Creates CLM-Access-style pooled ATAC patch tokens from the available aligned windows. |
| `tokenization/HiC/common.py` | Shared loader that reads aligned regions and extracts reference DNA sequences for Hi-C sequence tokenizers. |
| `tokenization/HiC/Best-k-mer/hic_tokenize.py` | Encodes each reference sequence as fixed-stride k-mers. |
| `tokenization/HiC/Best-BPE/hic_tokenize.py` | Learns/uses a byte-pair encoding vocabulary over reference sequences and writes token IDs. |
| `tokenization/HiC/DNAMotifTokenizer/hic_tokenize.py` | Greedy DNA motif tokenization, using a supplied motif file or built-in seed vocabulary. |

Tokenizer dependencies vary: common libraries include NumPy, pandas, and h5py; selected scripts may require `tokenizers`, `transformers`, PyTorch, `gtars`, or upstream model libraries. The included source cache does not replace pretrained weights or other optional upstream assets. Check each tokenizer README and run a small pilot before full preprocessing.

### `ENM5310_Top5_Package`

| File | Purpose |
|---|---|
| `controller/train_unified.py` | Self-contained Top5 trainer; selects a configuration, loads prepared NPZ or synthetic smoke inputs, trains and records checkpoints/metrics. |
| `pretraining/encoder/MAE/mae_encoder.py` | MAE multimodal transformer encoder. |
| `pretraining/decoder/MMVAE/mmvae_transformer_decoder.py` | MMVAE transformer decoder used by all five Top5 smoke configurations. |
| `pretraining/decoder/MAE/mae_decoder.py` | MAE decoder module included for other supported configurations. |
| `masking/MAE_patching/mask_tokens.py` | MAE token masking implementation. |
| `masking/4M_target/target_masker.py` | 4M-style target masker. |
| `masking/scGPT_attention_masker.py` | scGPT-style attention masker. |
| `masking/selective_masker.py` | Selective/STM-style masker. |

The Top5 package exists once, at the workspace root. Colab notebooks that need its model assets refer to the sibling `ENM5310_Top5_Package` folder beside `ENM5310_Colab`; there is no nested Top5 copy inside `ENM5310_Colab`.

### Dataset notebook and non-code assets

- `ENM5310_Colab_Dataset/ENM5310_Colab_Dataset.ipynb` is the dataset-package notebook for working with the included Run23 data.
- `ENM5310_Colab_Dataset/MANIFEST.json` records byte sizes and SHA-256 hashes for cache artifacts.
- `ENM5310_Colab_Dataset/data/Chr19_chr20_gsm3271348_3271349_cached/` contains aligned RNA/ATAC arrays, region coordinates, Hi-C coordinates, and Enformer metadata.
- `ENM5310_Colab_Dataset/hg19.h5` is the reference genome used by sequence-based tokenizers.

The preparation controller uses the single tokenizer tree in the sibling `ENM5310_Colab_Tokenizers` directory.

## Sub-README guide

These local READMEs give package- or tokenizer-specific instructions and limitations:

| README | What it covers |
|---|---|
| `ENM5310_Colab/README.md` | Colab setup, training inputs, outputs, and scope of the reproduction workflow. |
| `ENM5310_Colab/results/TOP5_CPU_SMOKE_RUNS.md` | Top-five CPU smoke-run configurations and their recorded results. |
| `ENM5310_Colab_Dataset/README.md` | Dataset contents, manifest, and how to use the Run23 cache with the preprocessing controller. |
| `ENM5310_Colab_Tokenizers/README.md` | Tokenizer package overview, dependencies, external assets, and limitations. |
| `ENM5310_Colab_Tokenizers/tokenization/ATAC/ATAC2GRN-based/README.md` | ATAC2GRN-inspired tokenizer inputs, output, and proxy limitations. |
| `ENM5310_Colab_Tokenizers/tokenization/ATAC/Atacformer/README.md` | Atacformer universe, training-data preparation, tokenizer training, and tokenization workflow. |
| `ENM5310_Colab_Tokenizers/tokenization/ATAC/CLM-Access/README.md` | CLM-Access-style ATAC tokenization approach and expected cache inputs. |
| `ENM5310_Colab_Tokenizers/tokenization/HiC/Best-BPE/README.md` | Hi-C DNA sequence BPE tokenizer usage and options. |
| `ENM5310_Colab_Tokenizers/tokenization/HiC/Best-k-mer/README.md` | Hi-C fixed-length k-mer tokenizer usage and options. |
| `ENM5310_Colab_Tokenizers/tokenization/HiC/DNAMotifTokenizer/README.md` | DNA motif tokenizer usage and motif vocabulary options. |
| `ENM5310_Colab_Tokenizers/tokenization/RNA/BiRNA-BERT/README.md` | BiRNA-BERT adapter inputs, reference-sequence mode, and dependencies. |
| `ENM5310_Colab_Tokenizers/tokenization/RNA/RnaTokenizer/README.md` | RnaTokenizer adapter setup and expected input/output. |
| `ENM5310_Top5_Package/README.md` | Standalone Top5 package contents, installation, and command to reproduce a smoke run. |
| `ENM5310_Top5_Package/results/TOP5_CPU_SMOKE_RUNS.md` | Top-five run settings and provenance for the standalone package. |
