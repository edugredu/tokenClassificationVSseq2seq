#!/usr/bin/env python3
"""Reviewer-requested sensitivity (AI review 6, M3; post hoc): occurrence-aware generative alignment.

The scored pipeline maps each generated string to its FIRST verbatim occurrence. The sequential rule maps the n-th
generated mention of a string to its n-th verbatim occurrence (gold-independent). This script
 1. checks that the first-occurrence rule recomputed from the raw outputs reproduces the cached counts;
 2. re-tests the pipeline family (token classification vs generation, no CPT, clean decoding, common document-level
    gold, official 3-class scoring) with sequentially aligned generative outputs, and the paired contrast
    sequential vs first-occurrence on the same outputs;
 3. reports repeated generated strings per output under clean and penalized decoding.
Output: seq_alignment.csv, seq_alignment.json
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from autofix_ablation import as_set, variants, G
from generative_diagnostics import sequential, drop_unclear
from bootstrap_stats import f1, holm

OUT = Path(__file__).resolve().parent
SEEDS = ["1234", "2025", "42"]
B = 10000
GEN = {m: [G / f"nopenalty/final_predictions_base_{m}_s{s}.jsonl" for s in SEEDS] for m in ["llama2", "llama3", "llama3_1", "llama3_2"]}
GEN.update({m: [G / f"e7/outputPrompts/final_predictions_e7_{m}_s{s}.jsonl" for s in SEEDS] for m in ["qwen3_8b", "salamandra_7b"]})
PEN = {m: [G / f"base_control/outputPrompts/final_predictions_base_{m}_s{s}.jsonl" for s in SEEDS] for m in ["llama3", "llama3_1", "llama3_2"]}


def doc_counts(files, rule):
    arr = np.zeros((3, 3, 250), dtype=np.int64)  # [seed, k, doc]
    rep = []
    for si, path in enumerate(files):
        for l in open(path):
            r = json.loads(l)
            d, text = int(r["sample_id"]), r["input"]["INPUT_TEXT"]
            g = drop_unclear(as_set(r["ground_truth"]))
            pred = variants(r["raw_entities"], text)["+type+offset"] if rule == "first" else sequential(r["raw_entities"], text)
            p = drop_unclear(as_set(pred))
            arr[si, :, d] += [len(p & g), len(p - g), len(g - p)]
            txts = [e.get("text").strip() for e in r["raw_entities"] if isinstance(e.get("text"), str) and e.get("text").strip()]
            rep.append(sum(c - 1 for c in Counter(txts).values()))
    return arr, float(np.mean(rep))


def main():
    rng = np.random.default_rng(20261215)
    W = rng.multinomial(250, np.full(250, 1 / 250), size=B).astype(np.float64)
    S = {k: rng.integers(0, 3, size=(B, 3)) for k in "ab"}
    S["paired"] = S["a"]

    def boot(a, arm):
        T = np.einsum("bd,skd->bsk", W, a.astype(np.float64))
        tot = np.take_along_axis(T, S[arm][:, :, None], axis=1).sum(1)
        return f1(tot[:, 0], tot[:, 1], tot[:, 2]) * 100

    pooled = lambda a: float(f1(*a.sum((0, 2))) * 100)
    z = np.load(OUT / "counts_cache_clean.npz")
    cache = {k.replace("__", "|"): v for k, v in z.items()}  # [seed, variant, type, k, doc]
    # common gold for TC: add the entities missing from the sentence-level gold as false negatives (3-class, all types)
    g_gen, g_tc = cache["gen|llama3_1|base_control"][0, 1, 0], cache["tc|llama3_1|baseline"][0, 1, 0]
    missing = (g_gen[0] + g_gen[2]) - (g_tc[0] + g_tc[2])
    info, fam_p, fam_s = {}, [], []
    for m, files in GEN.items():
        first, rep_clean = doc_counts(files, "first")
        key = f"gen|{m}|base_control"
        info[m] = {"first_matches_cache": bool((first == cache[key][:, 1, 0]).all()), "repeats_per_output_clean": round(rep_clean, 2)}
        seq, _ = doc_counts(files, "seq")
        tc = cache[f"tc|{m}|baseline"][:, 1, 0].copy()
        tc[:, 2] += missing
        d = boot(tc, "a") - boot(seq, "b")
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
        fam_p.append([f"P1-seq: TC vs Gen (sequential alignment)", f"tc|{m}", f"gen|{m}|seq", round(pooled(tc), 2), round(pooled(seq), 2),
                      round(pooled(tc) - pooled(seq), 2), round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2), p])
        d = boot(seq, "paired") - boot(first, "paired")
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
        fam_s.append([f"A1: sequential vs first-occurrence (same outputs)", f"gen|{m}|seq", f"gen|{m}|first", round(pooled(seq), 2),
                      round(pooled(first), 2), round(pooled(seq) - pooled(first), 2), round(float(np.percentile(d, 2.5)), 2),
                      round(float(np.percentile(d, 97.5)), 2), p])
        print(m, info[m], fam_p[-1][3:], fam_s[-1][3:6], flush=True)
    for m, files in PEN.items():
        info[m]["repeats_per_output_penalized"] = round(doc_counts(files, "first")[1], 2)
    rows = []
    for fam in (fam_p, fam_s):
        for r, adj in zip(fam, holm(np.array([x[-1] for x in fam]))):
            rows.append(r + [round(float(adj), 4), "yes" if adj < 0.05 else "no"])
    with open(OUT / "seq_alignment.csv", "w", newline="") as f:
        csv.writer(f).writerows([["family", "A", "B", "F1_A", "F1_B", "dF1", "CI95_low", "CI95_high", "p_boot", "p_holm", "significant"]] + rows)
    json.dump(info, open(OUT / "seq_alignment.json", "w"), indent=1)
    for r in rows:
        print(*r)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
