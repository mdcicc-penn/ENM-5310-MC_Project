#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parents[1]));from common import load
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--limit',type=int);p.add_argument('--cache-dir',type=Path,default=None);p.add_argument('--vocab-size',type=int,default=1024);a=p.parse_args();seq,reg=load(a.limit,cache=a.cache_dir) if a.cache_dir else load(a.limit)
 from tokenizers import Tokenizer
 from tokenizers.models import BPE
 from tokenizers.trainers import BpeTrainer
 from tokenizers.pre_tokenizers import Split
 tok=Tokenizer(BPE(unk_token='[UNK]'));tok.pre_tokenizer=Split(pattern='',behavior='isolated');trainer=BpeTrainer(vocab_size=a.vocab_size,min_frequency=100,special_tokens=['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]'],initial_alphabet=list('ACGTN'));tok.train_from_iterator(seq,trainer=trainer)
 ids=[np.asarray(tok.encode(s).ids,dtype=np.int32) for s in seq];a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,input_ids=np.asarray(ids,dtype=object),sample_id=np.arange(len(seq)),chrom=reg.chrom.to_numpy(),start_bp=reg.start_bp.to_numpy(),end_bp=reg.end_bp.to_numpy());tok.save(str(a.output.with_suffix('.json')));a.output.with_suffix('.metadata.json').write_text(json.dumps({'tokenizer':'BPE','vocab_size':tok.get_vocab_size(),'min_frequency':100,'assembly':'hg19'},indent=2)+'\n')
if __name__=='__main__':main()
