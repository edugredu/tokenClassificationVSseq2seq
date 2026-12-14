#!/usr/bin/env python3
"""Encoder baseline for PharmaCoNER (reviewer R2.7).

Full fine-tuning of a bidirectional encoder with the same data, label set,
BIO -> BRAT conversion and official evaluator used for the Llama token
classification runs (llama3_pharmacoNER_31.py + inference_v2.py), so that
scores are directly comparable.
"""
import argparse
import os
import subprocess

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from inference_v2 import convert_to_brat


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_id", default="PlanTL-GOB-ES/roberta-base-biomedical-clinical-es")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--dataset_path", type=str, default="", help="E9: load_from_disk dataset instead of PharmaCoNER")
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.01)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    if args.dataset_path:  # E9: MultiCardioNER (Data/multicardioner/convert_e9.py)
        from datasets import load_from_disk
        print(f"[INFO] Loading dataset from {args.dataset_path}")
        ds = load_from_disk(args.dataset_path)
    else:
        ds = load_dataset("PlanTL-GOB-ES/pharmaconer")
    label_list = ds["train"].features["ner_tags"].feature.names
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label2id.items()}

    tok_kwargs = {"add_prefix_space": True} if "roberta" in args.model_id.lower() else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, **tok_kwargs)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_id, num_labels=len(label_list), id2label=id2label, label2id=label2id
    )

    def tokenize_and_align(examples):
        enc = tokenizer(examples["tokens"], is_split_into_words=True,
                        max_length=args.max_length, truncation=True)
        labels = []
        for i, tags in enumerate(examples["ner_tags"]):
            prev, ids = None, []
            for w in enc.word_ids(batch_index=i):
                ids.append(-100 if w is None or w == prev else tags[w])
                prev = w
            labels.append(ids)
        enc["labels"] = labels
        return enc

    tok_ds = ds.map(tokenize_and_align, batched=True, remove_columns=ds["train"].column_names)

    def compute_metrics(p):
        # Token-level micro-F1 over non-O labels; only used for checkpoint selection.
        preds = np.argmax(p.predictions, axis=2)
        mask = p.label_ids != -100
        y, yhat = p.label_ids[mask], preds[mask]
        tp = np.sum((yhat == y) & (y != 0))
        prec = tp / max(np.sum(yhat != 0), 1)
        rec = tp / max(np.sum(y != 0), 1)
        return {"f1": 2 * prec * rec / max(prec + rec, 1e-9)}

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=args.seed,
        report_to="none",
        bf16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_ds["train"],
        eval_dataset=tok_ds["validation"],
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    if args.dataset_path:  # E9: document-level character-span predictions, then stop
        from e9_tc_predict import write_doc_predictions
        write_doc_predictions(trainer.model, tokenizer, ds["test"], id2label, args.max_length,
                              8, os.path.join(args.output_dir, "e9_pred_doc"))
        return

    # Test inference + BRAT export, identical to inference_v2.py
    model = trainer.model.eval()
    device = model.device
    pred_dir = os.path.join(args.output_dir, "brat_ann_pred")
    gold_dir = os.path.join(args.output_dir, "brat_ann_gold")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gold_dir, exist_ok=True)
    test_ds = ds["test"]
    for element in test_ds:
        with open(os.path.join(gold_dir, f"{element['id']}.ann"), "w") as f:
            for ann in convert_to_brat(element, id2label):
                f.write(f"{ann}\n")
    for start in tqdm(range(0, len(test_ds), args.batch_size)):
        batch = test_ds[start:start + args.batch_size]
        inputs = tokenizer(batch["tokens"], is_split_into_words=True, padding="longest",
                           max_length=args.max_length, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            preds = model(**inputs).logits.argmax(dim=-1).tolist()
        for i, (pred, tokens, sid) in enumerate(zip(preds, batch["tokens"], batch["id"])):
            aligned, prev = [], None
            for p_, w in zip(pred, inputs.word_ids(batch_index=i)):
                if w is not None and w != prev:
                    aligned.append(p_)
                prev = w
            aligned = aligned[:len(tokens)] + [0] * (len(tokens) - len(aligned))
            with open(os.path.join(pred_dir, f"{sid}.ann"), "w") as f:
                for ann in convert_to_brat({"tokens": tokens, "ner_tags": aligned}, id2label):
                    f.write(f"{ann}\n")

    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run(["python", os.path.join(here, "PharmacoNER/Evaluacion/evaluate.py"),
                    "ner", gold_dir, pred_dir], check=True)


if __name__ == "__main__":
    main()
