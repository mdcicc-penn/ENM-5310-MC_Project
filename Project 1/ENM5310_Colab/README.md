# ENM_5310 Colab reproduction package

Compact reproduction of one masked reconstruction path: MAE encoder + MAE decoder + 4M target masking. Other permutation options and cluster artifacts are omitted.

## Colab
1. Upload/extract `ENM5310_Colab.zip` (or place its folder in Drive).
2. Select Runtime → Change runtime type → GPU.
3. Install dependencies with `!pip -q install -r requirements.txt`.
4. Open and run `ENM5310_Colab.ipynb`; default is a synthetic smoke test.
5. To train on real data set `USE_REAL_DATA=True` and provide `data/tokenized.npz`.

The NPZ must contain one or more aligned numeric arrays named `rna`, `atac`, `hic`, padded to consistent lengths; optional `<modality>_valid` arrays mark valid positions. Integer arrays mean token IDs; floating arrays mean continuous features. Synthetic smoke results are not scientific results.

The archive excludes Run23 datasets, references, pretrained tokenizer weights, and real tokenized data. It reproduces this training code path, not tokenizer fitting or the original biological experiments. Create a held-out split before preparing the NPZ and evaluate that split separately; the trainer does not implement a held-out evaluation loop.

The trainer saves an epoch resume state and final checkpoint/metrics. Save `outputs/` to mounted Drive to persist across Colab sessions. GPU capacity and session duration vary.

## Existing CPU smoke-run reference

The project’s top five basic CPU smoke runs are included in `results/TOP5_CPU_SMOKE_RUNS.md` and `results/top5_cpu_smoke_runs.csv`. They are 10-step runs and are not meaningful model-quality comparisons.
