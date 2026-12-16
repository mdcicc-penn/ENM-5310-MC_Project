# DNAMotifTokenizer Hi-C tokenizer

Implements the paper's greedy longest-match motif tokenization pattern over
the hg19 Run23 windows. A custom motif list can be supplied one motif per line
with `--motif-file`; the default vocabulary is a small deterministic DNA seed
vocabulary and should be replaced with JASPAR/ENCODE motif sequences for a
biologically informed run.

Run `python hic_tokenize.py --limit 10 --output pilot.npz` or submit `job.sh`.
