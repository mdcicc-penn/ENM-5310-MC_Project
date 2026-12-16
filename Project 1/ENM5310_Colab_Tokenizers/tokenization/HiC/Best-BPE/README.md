# Best BPE Hi-C tokenizer

Trains a DNA BPE tokenizer on the Run23 hg19 windows using the paper's best
overall vocabulary size, 1024, with minimum frequency 100. The learned JSON
vocabulary is saved beside the tokenized NPZ.

Run `python hic_tokenize.py --limit 10 --output pilot.npz` or submit `job.sh`.
