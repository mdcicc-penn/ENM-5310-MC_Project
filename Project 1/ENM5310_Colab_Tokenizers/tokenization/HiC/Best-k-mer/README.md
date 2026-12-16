# Best k-mer Hi-C tokenizer

Uses the paper's best-performing non-overlapping 6-mer configuration
(`k=6`, `stride=6`) on the hg19 sequence for each Run23 2-Mb Hi-C window.

Run `python hic_tokenize.py --limit 10 --output pilot.npz` or submit `job.sh`.
