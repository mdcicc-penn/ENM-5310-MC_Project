from pathlib import Path
import h5py, numpy as np, pandas as pd

DATASET_ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "ENM5310_Colab_Dataset").is_dir())
CACHE = DATASET_ROOT / "ENM5310_Colab_Dataset" / "data" / "Chr19_chr20_gsm3271348_3271349_cached"
GENOME = DATASET_ROOT / "ENM5310_Colab_Dataset" / "hg19.h5"

def load(limit=None, cache=CACHE, genome_path=GENOME):
    with (cache/'sample_regions_chr19_chr20_2mb.pkl').open('rb') as f: regions=pd.read_pickle(f).reset_index(drop=True)
    with h5py.File(genome_path,'r') as genome:
        n=len(regions) if limit is None else min(int(limit),len(regions)); seq=[]
        for row in regions.iloc[:n].itertuples(index=False):
            key=str(row.chrom).replace('chr',''); arr=np.asarray(genome[key])
            letters=np.array(['A','C','G','T']); seq.append(''.join(letters[np.argmax(arr[int(row.start_bp):int(row.end_bp)],axis=1)]))
    return seq, regions.iloc[:n]

def kmers(seq,k,stride):
    return [seq[i:i+k] for i in range(0,max(0,len(seq)-k+1),stride)]

