# Top five CPU smoke runs

Ranked by lowest `final_loss` among the 972 completed CPU runs in the project results. Each ran for 10 steps with seed 42. The tokenizer name is the manifest's single `tokenizer` field, not a separately specified RNA/ATAC/Hi-C tokenizer tuple.

| Rank | Run ID | Tokenizer | Masker | Encoder | Decoder | Seed | Steps | Final loss |
|---:|---|---|---|---|---|---:|---:|---:|
| 1 | `12921923de6f` | `atacformer` | `scgpt` | MAE | MMVAE | 42 | 10 | 0.3746663 |
| 2 | `5f7889a1fe28` | `hic_motif` | `4m` | MAE | MMVAE | 42 | 10 | 0.3746663 |
| 3 | `ad4f25056ece` | `atac2grn` | `mae` | MAE | MMVAE | 42 | 10 | 0.3746663 |
| 4 | `f2a92b54b093` | `rope` | `mae` | MAE | MMVAE | 42 | 10 | 0.3746663 |
| 5 | `51bf041d41c6` | `rna` | `stm` | MAE | MMVAE | 42 | 10 | 0.3752664 |

These are basic CPU smoke-test results. Their losses are nearly tied and should not be interpreted as evidence of model quality or as a meaningful configuration ranking. They are included as provenance/context for the Colab reproduction package.
