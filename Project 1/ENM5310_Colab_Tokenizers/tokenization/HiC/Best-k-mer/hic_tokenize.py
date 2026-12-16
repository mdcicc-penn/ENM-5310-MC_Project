#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
import numpy as np
DATASET_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "ENM5310_Colab_Dataset").is_dir())
sys.path.insert(0,str(Path(__file__).parents[1]))
from common import load,kmers
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--limit',type=int);p.add_argument('--cache-dir',type=Path,default=None);p.add_argument('--k',type=int,default=6);p.add_argument('--stride',type=int,default=6);a=p.parse_args(); seq,reg=load(a.limit,cache=a.cache_dir) if a.cache_dir else load(a.limit)
 vocab={f'[PAD]':0}; tokens=[]
 for s in seq:
  row=[]
  for x in kmers(s,a.k,a.stride): vocab.setdefault(x,len(vocab));row.append(vocab[x])
  tokens.append(np.asarray(row,dtype=np.int32))
 a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,input_ids=np.asarray(tokens,dtype=object),sample_id=np.arange(len(seq)),chrom=reg.chrom.to_numpy(),start_bp=reg.start_bp.to_numpy(),end_bp=reg.end_bp.to_numpy());a.output.with_suffix('.json').write_text(json.dumps({'tokenizer':'non-overlapping k-mer','k':a.k,'stride':a.stride,'vocab_size':len(vocab),'assembly':'hg19','sequence_source':str(DATASET_ROOT / "ENM5310_Colab_Dataset" / "hg19.h5")},indent=2)+'\n')
if __name__=='__main__':main()

