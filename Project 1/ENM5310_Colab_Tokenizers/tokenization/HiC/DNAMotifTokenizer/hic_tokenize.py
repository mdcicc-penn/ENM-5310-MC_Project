#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]));from common import load
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--limit',type=int);p.add_argument('--cache-dir',type=Path,default=None);p.add_argument('--motif-file',type=Path);a=p.parse_args();seq,reg=load(a.limit,cache=a.cache_dir) if a.cache_dir else load(a.limit)
 motifs=['A','C','G','T','AA','TT','CC','GG','CG','GC','AT','TA']
 if a.motif_file: motifs=[x.strip().upper() for x in a.motif_file.read_text().splitlines() if x.strip()]
 motifs=sorted(set(motifs),key=lambda x:(-len(x),x));vocab={m:i+1 for i,m in enumerate(motifs)};out=[]
 for s in seq:
  ids=[];i=0
  while i<len(s):
   hit=next((m for m in motifs if s.startswith(m,i)),None)
   if hit is None: ids.append(0);i+=1
   else: ids.append(vocab[hit]);i+=len(hit)
  out.append(np.asarray(ids,dtype=np.int32))
 a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,input_ids=np.asarray(out,dtype=object),sample_id=np.arange(len(seq)),chrom=reg.chrom.to_numpy(),start_bp=reg.start_bp.to_numpy(),end_bp=reg.end_bp.to_numpy());a.output.with_suffix('.json').write_text(json.dumps({'tokenizer':'greedy DNAMotifTokenizer','vocab_size':len(vocab)+1,'motif_count':len(motifs),'motif_source':str(a.motif_file) if a.motif_file else 'built-in DNA seed vocabulary','assembly':'hg19'},indent=2)+'\n')
if __name__=='__main__':main()
