#!/usr/bin/env python3
"""Resolve or create aligned modality token arrays for one production config."""
from __future__ import annotations
import argparse, fcntl, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TOKENIZER_ROOT=ROOT.parent/"ENM5310_Colab_Tokenizers"
DATASET_ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "ENM5310_Colab_Dataset").is_dir())
DEFAULT_CACHE=DATASET_ROOT/"ENM5310_Colab_Dataset"/"data"/"Chr19_chr20_gsm3271348_3271349_cached"
DEFAULT_ATACFORMER_UNIVERSE=TOKENIZER_ROOT/"tokenization/ATAC/Atacformer/hg19_training/run23_hg19_universe.bed"
TOKENS={
 "rna":{
  "birna":("tokenization/RNA/BiRNA-BERT/birna_tokenize.py","input_ids",["--from-hg19","--max-length"]),
  "rna":("tokenization/RNA/RnaTokenizer/rna_tokenize.py","input_ids",["--max-length"]),
  "rope":("tokenization/RNA/RoPE-based/rope_pca_tokenize.py","rope_pca_tokens",[]),
 },
 "atac":{
  "atacformer":("tokenization/ATAC/Atacformer/atac_tokenize.py","input_ids",[]),
  "clm_access":("tokenization/ATAC/CLM-Access/clm_access_tokenize.py","region_ids",[]),
  "atac2grn":("tokenization/ATAC/ATAC2GRN-based/atac2grn_tokenize.py","ocr_token_ids",[]),
 },
 "hic":{
  "hic_kmer":("tokenization/HiC/Best-k-mer/hic_tokenize.py","input_ids",[]),
  "hic_bpe":("tokenization/HiC/Best-BPE/hic_tokenize.py","input_ids",[]),
  "hic_motif":("tokenization/HiC/DNAMotifTokenizer/hic_tokenize.py","input_ids",[]),
 },
}

def invoke(script: Path, output: Path, limit: int, cache: Path, python: str, modality: str, tokenizer: str, atacformer_universe: Path):
    cmd=[python,str(script),"--output",str(output),"--limit",str(limit)]
    cmd += ["--cache-dir",str(cache)]
    if tokenizer == "birna": cmd += ["--from-hg19"]
    if tokenizer in ("birna","rna"): cmd += ["--max-length","400"]
    if tokenizer == "atacformer": cmd += ["--max-tokens","400","--universe",str(atacformer_universe)]
    # BiRNA requires the reference sequence, which the tokenizer script reads
    # from its separate hg19 HDF5 file.
    subprocess.run(cmd,check=True,cwd=ROOT)

def rows_as_tokens(array, key: str, rows: int, max_len: int):
    if array.dtype == object or array.ndim == 1:
        values=[np.asarray(x).reshape(-1)[:max_len] for x in array[:rows]]
        # ATAC2GRN stores genomic interval labels (e.g. ``chr19:...``).
        # Build a stable compact vocabulary across the requested rows so the
        # downstream embedding size remains proportional to observed tokens.
        if values and any(x.dtype.kind in "USO" for x in values):
            labels=sorted({str(v) for x in values for v in x if isinstance(v, (str, np.str_))})
            label_ids={label:index + 1 for index,label in enumerate(labels)}
            def numeric_tokens(x):
                converted=[]
                for value in x:
                    if isinstance(value, (str, np.str_)):
                        converted.append(label_ids[str(value)])
                    else:
                        converted.append(int(value))
                return np.asarray(converted, dtype=np.int64)
            values=[numeric_tokens(x) if x.dtype.kind in "USO" else x for x in values]
        dtype=np.result_type(*[x.dtype for x in values]) if values else np.int64
        padded=np.zeros((rows,max_len),dtype=dtype)
        valid=np.zeros((rows,max_len),dtype=bool)
        for i,x in enumerate(values): padded[i,:len(x)]=x; valid[i,:len(x)]=True
        return padded,valid
    data=np.asarray(array[:rows])
    if data.ndim>2: data=data.reshape(data.shape[0],data.shape[1],-1).mean(axis=-1)
    data=data[:,:max_len]
    valid=np.ones(data.shape,dtype=bool)
    if data.shape[1]<max_len:
        pad=max_len-data.shape[1]; data=np.pad(data,((0,0),(0,pad))); valid=np.pad(valid,((0,0),(0,pad)))
    return data,valid

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rna-tokenizer",required=True,choices=TOKENS["rna"])
    p.add_argument("--atac-tokenizer",required=True,choices=TOKENS["atac"])
    p.add_argument("--hic-tokenizer",required=True,choices=TOKENS["hic"])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cache-dir",type=Path,default=DEFAULT_CACHE)
    p.add_argument("--cache-root",type=Path,required=True)
    p.add_argument("--rows",type=int,default=2)
    p.add_argument("--length",type=int,default=64)
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--atacformer-universe",type=Path,default=DEFAULT_ATACFORMER_UNIVERSE,
                   help="hg19 BED universe used when the Atacformer tokenizer is selected")
    a=p.parse_args(); a.cache_root.mkdir(parents=True,exist_ok=True)
    chosen={"rna":a.rna_tokenizer,"atac":a.atac_tokenizer,"hic":a.hic_tokenizer}; arrays={}
    source_tag=hashlib.sha1(str(a.cache_dir.resolve()).encode()).hexdigest()[:10]
    artifact_paths={}
    for modality,name in chosen.items():
        script_rel,key,_=TOKENS[modality][name]
        tokenizer_tag=name
        if modality=="atac" and name=="atacformer":
            if not a.atacformer_universe.is_file() or a.atacformer_universe.stat().st_size==0:
                raise FileNotFoundError(f"Atacformer universe BED is missing or empty: {a.atacformer_universe}")
            universe_hash=hashlib.sha256(a.atacformer_universe.read_bytes()).hexdigest()[:12]
            tokenizer_tag=f"{name}__u{universe_hash}"
        artifact=a.cache_root/f"{source_tag}__{modality}__{tokenizer_tag}__n{a.rows}.npz"
        artifact_paths[modality]=str(artifact)
        lock_path=artifact.with_suffix(".lock")
        with lock_path.open("w") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not artifact.exists():
                temporary=artifact.with_name(artifact.stem+f".{os.getpid()}.tmp.npz")
                try:
                    invoke(TOKENIZER_ROOT/script_rel,temporary,a.rows,a.cache_dir,a.python,modality,name,a.atacformer_universe)
                    os.replace(temporary,artifact)
                finally:
                    temporary.unlink(missing_ok=True)
            with np.load(artifact,allow_pickle=True) as saved:
                if key not in saved.files: raise KeyError(f"{artifact} missing expected token field {key}; has {saved.files}")
                if "sample_id" in saved.files and not np.array_equal(saved["sample_id"][:a.rows],np.arange(a.rows)):
                    raise ValueError(f"{artifact} rows are not aligned to the first {a.rows} training samples")
                if saved[key].shape[0] < a.rows: raise ValueError(f"{artifact} contains fewer than {a.rows} tokenized samples")
                token,valid=rows_as_tokens(saved[key],key,a.rows,a.length)
            fcntl.flock(lock,fcntl.LOCK_UN)
        arrays[modality]=token; arrays[f"{modality}_valid"]=valid
    # Tokenizer fields are retained for provenance and training metrics.
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,**arrays)
    metadata={"tokenizers":chosen,"cache_dir":str(a.cache_dir),"rows":a.rows,"length":a.length,
              "artifacts":artifact_paths}
    if chosen["atac"]=="atacformer":
        if not a.atacformer_universe.is_file() or a.atacformer_universe.stat().st_size==0:
            raise FileNotFoundError(f"Atacformer universe BED is missing or empty: {a.atacformer_universe}")
        metadata["atacformer_universe"]={"path":str(a.atacformer_universe.resolve()),
                                          "sha256":hashlib.sha256(a.atacformer_universe.read_bytes()).hexdigest()}
    a.output.with_suffix(".json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps({"output":str(a.output),"tokenizers":chosen,"rows":a.rows,"length":a.length}))

if __name__=="__main__": main()

