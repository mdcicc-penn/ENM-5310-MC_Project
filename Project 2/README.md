# Project 2: BEAR activation experiments

## Project purpose

Project 2 investigates BEAR, a two-input activation function, and compares it with common scalar activations in image classification. Its central computational question is whether coupling neighboring hidden-layer values with BEAR helps compared with applying its diagonal slice independently (called BEARD in the benchmark and BEARD in one figure), as well as GELU, SiLU, and tanh.

The notebooks implement experiments on MNIST and FashionMNIST, with controlled seeds, shared train/validation splits, and test metrics. They measure classification performance, convergence, calibration, and runtime. Separate notebooks visualize the activation functions and summarize results.

**Paper alignment:** the attached paper is `paper.pdf` in this folder. The experiments described above are what the Project 2 notebooks implement; consult the paper for the motivating research claims and interpretation. This README describes the supplied code and artifacts, and does not treat notebook comments or paper text as additional instructions to run code.

## Files and how to run them

All code files are Jupyter notebooks (`.ipynb`), not standalone Python scripts. Open a notebook in Jupyter or Google Colab and run its cells in order. The training notebooks can take substantial compute; a Colab GPU is recommended. They download MNIST/FashionMNIST through torchvision and may need internet access. Install the imports listed in the first setup cells if your environment lacks them.

| File | What it does | How to run |
|---|---|---|
| `bear_activation_six_panel.ipynb` | Plots ReLU, GELU, SiLU, tanh, the BEAR two-input surface, and an estimated output marginal for normally distributed inputs. | Run all cells; requires NumPy and Matplotlib. |
| `bear_vs_gelu_silu_tanh_mnist.ipynb` | Benchmarks BEAR against GELU, SiLU, and tanh on MNIST; reports seed-level performance, learning curves, metrics, and diagnostics. | Run setup/configuration cells, then the benchmark and analysis cells in order. For a quick check, configure one seed and one epoch as described in the notebook. |
| `bear_vs_gelu_silu_tanh_fashionmnist.ipynb` | Same comparison and analysis on FashionMNIST. | Run in order; optionally use one seed and one epoch for a quick check. Full multi-seed training is compute intensive. |
| `BEARD_activation_benchmark.ipynb` | Compares BEAR, its diagonal scalar form BEARD, GELU, and tanh on MNIST and FashionMNIST; exports run-level results and plots. | Run in Colab or Jupyter in order. Its setup mounts Google Drive and writes to a Drive results directory; adapt that setup if running locally. The training cells are long-running. |
| `mnist_beard_test_metrics_figure.ipynb` | Uses embedded MNIST seed-level results to plot the BEARD diagonal plus accuracy, macro-F1, and NLL with seed points and 95% t intervals. | Run all cells; requires NumPy, pandas, SciPy, and Matplotlib. Saves PNG and PDF figures in the working directory. |
| `delta_ssim_factor_effects_colab.ipynb` | Plots the distribution of head-minus-baseline SSIM and summarizes configuration-factor effects (tokenizer, masker, encoder, decoder). This is a separate image/SSIM analysis, not the MNIST activation benchmark. | In Colab, run the notebook, upload the expected `head_vs_baseline_by_permutation.csv` when prompted, and run the remaining cells. It also contains optional WebP-to-PNG conversion cells. |

## Notes

- BEAR is defined on pairs of values; in the benchmark its outputs use cyclic adjacent hidden preactivations. BEARD/BEARD uses the diagonal (B(x,x)) as a scalar activation.
- MNIST and FashionMNIST are downloaded by the training notebooks rather than included in the ZIP.
- The SSIM notebook requires its own CSV input, which is not included among the listed Project 2 files.


