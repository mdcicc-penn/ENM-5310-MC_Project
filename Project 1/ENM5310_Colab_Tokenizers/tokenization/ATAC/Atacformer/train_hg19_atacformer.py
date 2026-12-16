#!/usr/bin/env python3
"""Train an Atacformer from scratch using a Run 23-derived hg19 universe."""

from __future__ import annotations

import argparse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--universe", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1.5e-4)
    p.add_argument("--max-length", type=int, default=8192)
    args = p.parse_args()

    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments
    from atacformer import (
        AtacformerConfig,
        AtacformerForReplacedTokenDetection,
        DataCollatorForReplacedTokenDetection,
        TrainingTokenizer,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("medium")
    data = Dataset.from_parquet(args.dataset).train_test_split(test_size=0.1, seed=42)
    tokenizer = TrainingTokenizer(args.universe)
    config = AtacformerConfig(
        use_pos_embeddings=False,
        vocab_size=tokenizer.vocab_size,
        hidden_size=192,
        num_hidden_layers=6,
        num_attention_heads=8,
        intermediate_size=768,
        max_position_embeddings=args.max_length,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = AtacformerForReplacedTokenDetection(config).to(torch.bfloat16)
    collator = DataCollatorForReplacedTokenDetection(tokenizer=tokenizer, mlm_probability=0.45)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="epoch",
        logging_steps=10,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=500,
        bf16=True,
        max_grad_norm=1.0,
        remove_unused_columns=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=data["train"],
        eval_dataset=data["test"],
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
