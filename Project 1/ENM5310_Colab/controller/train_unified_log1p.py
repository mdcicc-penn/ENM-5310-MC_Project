#!/usr/bin/env python3
"""Small, schema-tolerant trainer used by the ENM5310 permutation controller.

The component implementations intentionally expose two families of interfaces:
the Run23 MMVAE tensor interface and the dictionary interface used by MAE and
Geneformer.  This entry point normalizes a batch into either interface, trains
one reconstruction step, and writes a checkpoint/metrics/curves.  Real data
can be supplied as an ``.npz`` with ``rna``, ``atac`` and/or ``hic`` arrays;
without it, deterministic synthetic genomic-like tensors provide a smoke-test
path for every registered permutation.
"""
from __future__ import annotations

import argparse, importlib.util, json, random, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn


def load_module(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return mod


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def batch_from_npz(path: str | None, batch_size: int | None, length: int, device: torch.device):
    if path:
        # Tokenizers with variable-length rows store an object array in NPZ.
        # The file is a locally generated tokenizer artifact, so load those
        # rows and normalize them before constructing tensors.
        arrays = np.load(path, allow_pickle=True)
        names = [n for n in ("rna", "atac", "hic") if n in arrays]
        if not names: raise ValueError("--data must contain at least one of rna, atac, hic")
        out = {n: torch.as_tensor(arrays[n] if batch_size is None else arrays[n][:batch_size], device=device) for n in names}
        valid = {n: (torch.as_tensor(arrays[f"{n}_valid"] if batch_size is None else arrays[f"{n}_valid"][:batch_size],device=device,dtype=torch.bool)
                     if f"{n}_valid" in arrays else torch.ones_like(out[n],dtype=torch.bool))
                 for n in names}
    else:
        x = torch.randn(batch_size, length, device=device)
        out = {"rna": x, "atac": x.clone(), "hic": x.clone()}
        valid = {n:torch.ones_like(v,dtype=torch.bool) for n,v in out.items()}
    return out,valid


def masks_for(modalities, valid_masks, ratio: float, masker: str, seed: int):
    """Build per-modality target masks with the configured masker adapter."""
    root=Path(__file__).resolve().parents[1]
    def load(path, name):
        return load_module(str(path))
    if masker == "mae":
        fn=load(root/"masking/MAE_patching/mask_tokens.py","mask_tokens").mask_tokens
        result={n: torch.as_tensor(fn(x.detach().cpu().numpy(),ratio,0,seed+i)[2],device=x.device,dtype=torch.bool) for i,(n,x) in enumerate(modalities.items())}
        return {n:mask & valid_masks[n] for n,mask in result.items()}
    if masker == "4m":
        fn=load(root/"masking/4M_target/target_masker.py","target_masker").sample_targets
        arrays={n:x.detach().cpu().numpy() for n,x in modalities.items()}
        result=fn(arrays,capacity_fraction=ratio,seed=seed)
        return {n:torch.as_tensor(np.stack([np.asarray(row,dtype=bool) for row in result["target_mask"][n]]),device=x.device,dtype=torch.bool) & valid_masks[n] for n,x in modalities.items()}
    if masker == "scgpt":
        fn=load(root/"masking/scGPT_attention_masker.py","attention_masker").attention_mask_tokens
        result={n:torch.as_tensor(fn(x.detach().cpu().numpy(),ratio,-1,seed+i)[2],device=x.device,dtype=torch.bool) for i,(n,x) in enumerate(modalities.items())}
        return {n:mask & valid_masks[n] for n,mask in result.items()}
    if masker == "stm":
        fn=load(root/"masking/selective_masker.py","selective_masker").selective_mask
        result={n:torch.as_tensor(fn(x.detach().cpu().numpy(),selection_fraction=ratio,seed=seed+i)[2],device=x.device,dtype=torch.bool) for i,(n,x) in enumerate(modalities.items())}
        return {n:mask & valid_masks[n] for n,mask in result.items()}
    raise ValueError(f"unknown masker: {masker}")


def family(path: str) -> str:
    stem = Path(path).stem.lower()
    if "mmvae" in stem:
        return "mmvae"
    if "geneformer" in stem:
        return "geneformer"
    if "mae" in stem:
        return "mae"
    raise ValueError(f"unrecognized model family: {path}")


def translate_dictionary(encoded):
    """Translate the shared MAE/Geneformer dictionary contract.

    Both families use the same 256-wide token-memory representation.  The
    translation is deliberately parameter-free: it preserves token memory and
    metadata rather than learning a cross-family projection.
    """
    return {
        "last_hidden_state": encoded["last_hidden_state"],
        "attention_mask": encoded.get("attention_mask"),
        "visible_indices": encoded.get("visible_indices"),
    }

def quality_metrics(pred, target):
    """TMI-compatible scalar metrics on flattened prediction/target arrays."""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    n = min(pred.size, target.size); pred, target = pred[:n], target[:n]
    if n == 0: return {"pcc": None, "spc": None, "mse": None, "ssim": None, "variance_retention": None, "cross_offdiag_r2_mean": None}
    mse = float(np.mean((pred - target) ** 2))
    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
    rp = np.argsort(np.argsort(pred)); rt = np.argsort(np.argsort(target))
    r2 = float(1.0 - np.sum((pred-target)**2) / max(np.sum((target-target.mean())**2), 1e-12))
    ssim = None
    try:
        from skimage.metrics import structural_similarity
        side = int(np.sqrt(n))
        if side > 1 and side * side == n:
            ssim = float(structural_similarity(pred[:side*side].reshape(side, side), target[:side*side].reshape(side, side), data_range=float(target.max()-target.min() or 1)))
    except (ImportError, ValueError):
        pass
    return {"pcc": corr(pred, target), "spc": corr(rp, rt), "mse": mse, "ssim": ssim,
            "variance_retention": float(np.var(pred) / max(np.var(target), 1e-12)),
            "cross_offdiag_r2_mean": r2}


def scatter_masked_reconstructions(modalities, decoded, inverse_log1p_modalities=None):
    inverse_log1p_modalities = set(inverse_log1p_modalities or ())
    """Scatter masked predictions back into full per-modality arrays.

    Visible values remain zero padding in the saved metric arrays.  The mask
    identifies the only positions eligible for masked SSIM scoring.
    """
    recon, targets, masks = {}, {}, {}
    for name, rows in decoded["predictions"].items():
        source = modalities[name].detach().cpu().numpy()
        if source.dtype.kind not in "fc":  # classification logits need a separate metric
            continue
        pred_full = np.zeros_like(source, dtype=np.float64)
        target_full = np.zeros_like(source, dtype=np.float64)
        mask_full = np.zeros(source.shape, dtype=bool)
        positions = decoded["target_positions"][name]
        for i, row in enumerate(rows):
            if not len(row):
                continue
            idx = positions[i].detach().cpu().numpy()
            values = row.detach().cpu().numpy()
            if name in inverse_log1p_modalities:
                values = np.expm1(np.maximum(values, 0.0))
            target = source[i, idx]
            if values.ndim > target.ndim:
                values = values.reshape(target.shape)
            pred_full[i, idx] = values
            target_full[i, idx] = target
            mask_full[i, idx] = True
        recon[name], targets[name], masks[name] = pred_full, target_full, mask_full
    return recon, targets, masks


def masked_ssim(recon, targets, masks):
    """Compute modality-aware SSIM, including one-dimensional sequences."""
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        return None
    scores = []
    weights = []
    for name in recon:
        for pred, target, eligible in zip(recon[name], targets[name], masks[name]):
            pred, target, eligible = (np.asarray(x).reshape(-1) for x in (pred, target, eligible))
            if pred.size < 4 or not eligible.any():
                continue
            try:
                # SSIM supports 1-D genomic tracks; do not discard valid
                # non-square modality outputs just because they are sequences.
                _, ssim_map = structural_similarity(
                    pred, target,
                    data_range=float(target.max() - target.min() or 1),
                    win_size=min(7, pred.size if pred.size % 2 else pred.size - 1),
                    full=True,
                )
                scores.append(float(np.asarray(ssim_map)[eligible].mean()))
                weights.append(int(eligible.sum()))
            except ValueError:
                continue
    return float(np.average(scores, weights=weights)) if scores else None


class LatentToMemory(nn.Module):
    """Small MMVAE-to-token-memory graft: one linear projection, then repeat."""

    def __init__(self, latent_dim=128, memory_dim=256):
        super().__init__()
        self.projection = nn.Linear(latent_dim, memory_dim)

    def forward(self, z, length):
        return self.projection(z).unsqueeze(1).expand(-1, length, -1)


class MemoryToLatent(nn.Module):
    """Small token-memory-to-MMVAE graft: masked mean, then one projection."""

    def __init__(self, memory_dim=256, latent_dim=128):
        super().__init__()
        self.projection = nn.Linear(memory_dim, latent_dim)

    def forward(self, encoded):
        h = encoded["last_hidden_state"]
        mask = encoded.get("attention_mask")
        if mask is None:
            pooled = h.mean(dim=1)
        else:
            weights = mask.to(h.dtype).unsqueeze(-1)
            pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.projection(pooled)


class MultimodalMMVAEEncoder(nn.Module):
    """Encode every modality with its own MMVAE block, then fuse latents."""

    def __init__(self, encoder_cls, modalities, lengths, vocab_sizes, z_dim=128):
        super().__init__()
        self.z_dim = z_dim
        self.blocks = nn.ModuleDict({
            name: encoder_cls(
                input_dim=lengths[name], ctx_dim=0, z_dim=z_dim,
                vocab_size=vocab_sizes.get(name),
            )
            for name in modalities
        })
        self.fusion = nn.Sequential(
            nn.Linear(2 * z_dim * len(modalities), 2 * z_dim),
            nn.GELU(),
            nn.Linear(2 * z_dim, 2 * z_dim),
        )

    def forward(self, modalities, masks=None):
        per_modality = []
        for name, block in self.blocks.items():
            per_modality.append(block(modalities[name], mask=None if masks is None else masks.get(name)))
        return self.fusion(torch.cat(per_modality, dim=-1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rna-tokenizer",choices=("birna","rna","rope"),required=True)
    p.add_argument("--atac-tokenizer",choices=("atacformer","clm_access","atac2grn"),required=True)
    p.add_argument("--hic-tokenizer",choices=("hic_kmer","hic_bpe","hic_motif"),required=True)
    p.add_argument("--masker",choices=("mae","4m","scgpt","stm"),required=True); p.add_argument("--encoder", required=True)
    p.add_argument("--decoder", required=True); p.add_argument("--seed", type=int, default=17)
    p.add_argument("--output", required=True); p.add_argument("--data")
    p.add_argument("--steps", type=int, default=10,
                   help="optimizer steps when --epochs is not provided")
    p.add_argument("--epochs", type=int,
                   help="full shuffled passes over every row in --data")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--length", type=int, default=64); p.add_argument("--mask-ratio", type=float, default=.75)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--device", default="cpu")
    args = p.parse_args(); seed_all(args.seed)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    modalities, valid_masks = batch_from_npz(args.data, None, args.length, device)
    dataset_size=next(iter(modalities.values())).shape[0]
    if dataset_size < 1: raise ValueError("tokenized training data has no rows")
    length = next(iter(modalities.values())).shape[1]
    em, dm = load_module(args.encoder), load_module(args.decoder)
    enc_family, dec_family = family(args.encoder), family(args.decoder)
    vocab = {n: int(x.max().item()) + 1 for n, x in modalities.items()
             if x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)}
    dims = {n: (x.shape[-1] if x.ndim > 2 else 1) for n, x in modalities.items() if n not in vocab}
    if dims:
        print(f"[log1p] Continuous regression modalities: {sorted(dims)}")
    else:
        print("[log1p] No continuous modalities detected; integer token IDs remain on cross-entropy.")
    output_dims = dims or {n: 1 for n in modalities}

    if enc_family == "mmvae":
        encoder = MultimodalMMVAEEncoder(
            em.MMVAETransformerEncoder, list(modalities),
            {n: x.flatten(1).shape[1] for n, x in modalities.items()}, vocab,
        )
    elif enc_family == "mae":
        encoder = em.MAEEncoder(em.MAEEncoderConfig(dim=256, depth=2, heads=8, max_visible_tokens=256), vocab, dims)
    else:
        encoder = em.GeneformerEncoder(em.GeneformerEncoderConfig(dim=256, depth=2, heads=8, max_tokens_per_sample=256), vocab, dims)

    if dec_family == "mmvae":
        decoder = dm.MMVAETransformerDecoder(z_dim=128, ctx_dim=0, output_dim=length)
        graft = None if enc_family == "mmvae" else MemoryToLatent()
    elif dec_family == "mae":
        decoder = dm.MAEDecoder(dm.MAEDecoderConfig(dim=256, decoder_dim=256, depth=2, heads=8, max_target_tokens=256), output_dims, vocab, dims)
        graft = None if enc_family != "mmvae" else LatentToMemory()
    else:
        decoder = dm.GeneformerMirrorDecoder(dm.GeneformerDecoderConfig(dim=256, depth=2, heads=8, max_targets_per_sample=256), output_dims, vocab, dims)
        graft = None if enc_family != "mmvae" else LatentToMemory()

    modules = {"encoder": encoder, "decoder": decoder}
    if graft is not None:
        modules["graft"] = graft
    model = nn.ModuleDict(modules).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr); curves=[]
    resume_path = out / "training_state.pt"
    start_epoch = 0
    resumed_steps = 0
    if args.epochs is not None and resume_path.is_file():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
        curves = state.get("curves", [])
        resumed_steps = int(state.get("steps", 0))
    final_pred = final_target = None
    final_recon = final_targets = final_masks = None
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    total_steps = resumed_steps
    epoch_count = args.epochs if args.epochs is not None else 1
    for epoch in range(start_epoch, epoch_count):
      if args.epochs is not None:
        # Every epoch visits every row exactly once; the final batch may be
        # smaller. This makes the epoch count meaningful for the full corpus.
        batches = torch.randperm(dataset_size, device=device).split(args.batch_size)
      else:
        batches = [torch.randint(dataset_size, (args.batch_size,), device=device)
                   for _ in range(args.steps)]
      epoch_loss_sum = 0.0
      epoch_updates = 0
      for indices in batches:
        step = total_steps
        batch_modalities={n:x[indices] for n,x in modalities.items()}
        batch_valid={n:x[indices] for n,x in valid_masks.items()}
        masks = masks_for(batch_modalities, batch_valid, args.mask_ratio, args.masker, args.seed + step)
        if enc_family == "mmvae":
            encoded = encoder(batch_modalities, masks=masks)
            if dec_family == "mmvae":
                z = encoded[:, :128]
            else:
                # MMVAE returns concatenated mean/log-variance parameters;
                # use the mean half as the latent presented to the graft.
                memory = graft(encoded[:, :128], length)
                encoded = {"last_hidden_state": memory, "attention_mask": torch.ones(memory.shape[:2], dtype=torch.bool, device=device), "visible_indices": None}
        else:
            encoded = encoder(batch_modalities, masks=masks)
            if dec_family == "mmvae":
                z = encoded["last_hidden_state"]
                z = graft(encoded)
        if dec_family == "mmvae":
            if "rna" in vocab:
                raise ValueError("The MMVAE MSE branch requires continuous RNA targets; integer token IDs are categorical.")
            target = batch_modalities["rna"].float()
            if not torch.isfinite(target).all():
                raise ValueError("RNA regression targets must be finite.")
            if torch.any(target < 0):
                raise ValueError("log1p requires nonnegative RNA targets.")
            target_log = torch.log1p(target)
            pred_log = decoder(z)["prediction"]
            loss = nn.functional.mse_loss(pred_log, target_log)
            final_pred = np.expm1(np.maximum(pred_log.detach().cpu().numpy(), 0.0))
            final_target = target.detach().cpu().numpy()
            # MMVAE decoders emit a full RNA track rather than sparse target
            # rows. Represent it in the same modality-aware format as the
            # token decoders so SSIM is computed for this family too.
            final_recon = {"rna": final_pred}
            final_targets = {"rna": final_target}
            final_masks = {"rna": batch_valid["rna"].detach().cpu().numpy()}
        else:
            encoded = translate_dictionary(encoded)
            decoded = decoder(encoded, batch_modalities, target_masks=masks)
            losses = []
            for name, rows in decoded["predictions"].items():
                positions = decoded["target_positions"][name]
                for i, pred in enumerate(rows):
                    if not len(pred): continue
                    target = batch_modalities[name][i][positions[i]]
                    if name in vocab:
                        # Token IDs are categorical labels; do not log-transform them.
                        losses.append(nn.functional.cross_entropy(pred, target.long()))
                    else:
                        target = target.float()
                        if target.ndim == 1: target = target.unsqueeze(-1)
                        if not torch.isfinite(target).all():
                            raise ValueError(f"{name} regression targets must be finite.")
                        if torch.any(target < 0):
                            raise ValueError(f"log1p requires nonnegative {name} targets.")
                        target_log = torch.log1p(target)
                        losses.append(nn.functional.mse_loss(pred, target_log))
            if not losses: raise RuntimeError("mask ratio selected no reconstruction targets")
            loss = torch.stack(losses).mean()
            pred_rows, target_rows = [], []
            for name, rows in decoded["predictions"].items():
                if name in vocab:
                    continue
                positions = decoded["target_positions"][name]
                for i, row in enumerate(rows):
                    if len(row):
                        pred_log = row.detach().cpu().numpy()
                        pred_rows.append(np.expm1(np.maximum(pred_log, 0.0)).reshape(-1))
                        target_rows.append(batch_modalities[name][i][positions[i]].detach().cpu().numpy().reshape(-1))
            if pred_rows:
                final_pred = np.concatenate(pred_rows); final_target = np.concatenate(target_rows)
                final_recon, final_targets, final_masks = scatter_masked_reconstructions(
                    batch_modalities, decoded, inverse_log1p_modalities=set(dims)
                )
        optim.zero_grad(); loss.backward(); optim.step()
        epoch_loss_sum += float(loss.detach())
        epoch_updates += 1
        if args.epochs is None:
            curves.append({"step": step, "epoch": epoch + 1, "loss": float(loss.detach())})
        total_steps += 1
      if args.epochs is not None:
        curves.append({"step": total_steps, "epoch": epoch + 1,
                       "loss": epoch_loss_sum / max(epoch_updates, 1)})
        temporary = resume_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optim.state_dict(),
                    "epoch": epoch + 1, "steps": total_steps,
                    "curves": curves}, temporary)
        temporary.replace(resume_path)
    torch.save({"model": model.state_dict(), "seed": args.seed, "config": vars(args)}, out / "checkpoint.pt")
    metrics = {"final_loss": curves[-1]["loss"], "steps": total_steps,
               "epochs": args.epochs, "dataset_rows": dataset_size,
               "batch_size": args.batch_size, "device": str(device), "metric_protocol": "TMI_Copy_Run11_Run17_Run21_Run23",
               "rna_tokenizer":args.rna_tokenizer,"atac_tokenizer":args.atac_tokenizer,"hic_tokenizer":args.hic_tokenizer,"masker":args.masker}
    if final_pred is not None and final_target is not None:
        np.savez_compressed(out / "evaluation_predictions_targets.npz", predictions=final_pred, targets=final_target)
        metrics.update(quality_metrics(final_pred, final_target))
    if final_recon is not None:
        np.savez_compressed(
            out / "masked_reconstructions.npz",
            **{f"{name}_prediction": values for name, values in final_recon.items()},
            **{f"{name}_target": values for name, values in final_targets.items()},
            **{f"{name}_mask": values for name, values in final_masks.items()},
        )
        score = masked_ssim(final_recon, final_targets, final_masks)
        if score is not None:
            metrics["ssim"] = score
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2)+"\n")
    (out / "curves.json").write_text(json.dumps(curves, indent=2)+"\n")


if __name__ == "__main__": main()
