"""E9 helper: token-classifier test predictions as document-level character spans.

Used by llama3_pharmacoNER_31.py and encoder_pharmaconer.py when --dataset_path is given (MultiCardioNER, built by
Data/multicardioner/convert_e9.py). Word-level predictions (first sub-token of each word) are decoded as BIO spans
and mapped to the character offsets stored in the dataset, then written as one BRAT file per document, so the
token classifiers are scored against the same document-level gold as the generative systems.
"""
import os
from collections import defaultdict

import torch
from tqdm import tqdm


def bio_spans(tags, offsets, id2label):
    """BIO tags (ids) + per-word [start, end] -> list of (type, start, end). An I- without a preceding B- starts a span."""
    spans, cur = [], None
    for t, (s, e) in zip(tags, offsets):
        lab = id2label[int(t)]
        if lab == "O":
            if cur:
                spans.append(cur)
            cur = None
        elif lab.startswith("B-") or cur is None or cur[0] != lab[2:]:
            if cur:
                spans.append(cur)
            cur = [lab[2:], s, e]
        else:
            cur[2] = e
    if cur:
        spans.append(cur)
    return [tuple(x) for x in spans]


def write_doc_predictions(model, tokenizer, test_ds, id2label, max_length, batch_size, out_dir):
    model = model.eval()
    device = model.device
    per_doc = defaultdict(list)
    docs = sorted(set(test_ds["doc_id"]))
    for start in tqdm(range(0, len(test_ds), batch_size)):
        batch = test_ds[start:start + batch_size]
        inputs = tokenizer(batch["tokens"], is_split_into_words=True, padding="longest",
                           max_length=max_length, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            preds = model(**inputs).logits.argmax(dim=-1).tolist()
        for i, (pred, tokens, offs, doc) in enumerate(zip(preds, batch["tokens"], batch["offsets"], batch["doc_id"])):
            aligned, prev = [], None
            for p_, w in zip(pred, inputs.word_ids(batch_index=i)):
                if w is not None and w != prev:
                    aligned.append(p_)
                prev = w
            aligned = aligned[:len(tokens)] + [0] * (len(tokens) - len(aligned))  # truncated words -> O
            per_doc[doc].extend(bio_spans(aligned, offs, id2label))
    os.makedirs(out_dir, exist_ok=True)
    for doc in docs:
        with open(os.path.join(out_dir, f"{doc}.ann"), "w", encoding="utf-8") as f:
            for k, (typ, s, e) in enumerate(sorted(set(per_doc[doc]), key=lambda x: (x[1], x[2]))):
                f.write(f"T{k + 1}\t{typ} {s} {e}\t-\n")
    print(f"[INFO] wrote document-level predictions for {len(docs)} documents to {out_dir}")
