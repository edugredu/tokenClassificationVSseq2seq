#!/usr/bin/env python3
"""Clean decoding with the inherited per-family settings vs a fixed, untuned clean configuration
(deterministic 3-beam, 1,300 new tokens) on the same base-start Llama adapters. Also compares the untuned clean
configuration with penalized decoding, so the decoding gain is shown without any setting from the preliminary search.

Same bootstrap as bootstrap_stats.py / decoding_bootstrap.py. Official 3-class scoring (UNCLEAR excluded).
Output: uniform_compare.csv
"""
import csv
from pathlib import Path

import numpy as np

from bootstrap_stats import read_ann, f1, holm

OUT = Path(__file__).resolve().parent
U = Path("/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/uniform")
MODELS = ["llama2", "llama3", "llama3_1", "llama3_2"]
SEEDS = ["1234", "2025", "42"]  # same order as the count caches, so adapters can be paired
B = 10000


def counts(gold_dir, pred_dir):
    arr = np.zeros((3, 250), dtype=np.int64)  # [k, doc], UNCLEAR excluded
    for g in sorted(gold_dir.glob("doc_*.ann")):
        d = int(g.stem.removeprefix("doc_"))
        gs = {x for x in read_ann(g) if x[0] != "UNCLEAR"}
        ps = {x for x in read_ann(pred_dir / g.name) if x[0] != "UNCLEAR"}
        arr[:, d] += [len(gs & ps), len(ps - gs), len(gs - ps)]
    return arr


def main():
    rng = np.random.default_rng(20261211)
    W = rng.multinomial(250, np.full(250, 1 / 250), size=B).astype(np.float64)
    S0 = rng.integers(0, 3, size=(B, 3))
    S = {"a": S0, "b": S0, "c": rng.integers(0, 3, size=(B, 3))}  # a/b paired (same adapters); c independent

    def boot(a, arm):
        T = np.einsum("bd,skd->bsk", W, a.astype(np.float64))
        tot = np.take_along_axis(T, S[arm][:, :, None], axis=1).sum(1)
        return f1(tot[:, 0], tot[:, 1], tot[:, 2]) * 100

    pooled = lambda a: float(f1(*a.sum((0, 2))) * 100)
    load = lambda f: {k.replace("__", "|"): z[:, 1, 0] for k, z in np.load(OUT / f).items()}
    tuned, pen = load("counts_cache_clean.npz"), load("counts_cache.npz")
    rows, ps = [], []
    for m in MODELS:
        uni = np.stack([counts(U / f"final_predictions_base_{m}_s{s}_brat_gold", U / f"final_predictions_base_{m}_s{s}_brat_fixed")
                        for s in SEEDS])
        valid = np.mean([np.mean([json_ok for json_ok in valid_json(U / f"final_predictions_base_{m}_s{s}.jsonl")]) for s in SEEDS]) * 100
        for ref_name, ref in (("clean_tuned", tuned), ("penalized", pen)):
            r = ref[f"gen|{m}|base_control"]
            d = boot(uni, "a") - boot(r, "b")  # same base-start adapters in both arms: paired
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
            rows.append([m, ref_name, round(pooled(uni), 2), round(pooled(r), 2), round(pooled(uni) - pooled(r), 2),
                         round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2), p, round(valid, 1)])
            ps.append(p)
        if m == "llama3_1":
            uni31 = uni
    # Qwen3 vs Llama 3.1 in generation with IDENTICAL (fixed, untuned) decoding: different models, independent seeds
    q = tuned["gen|qwen3_8b|base_control"]
    d = boot(q, "c") - boot(uni31, "a")
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
    rows.append(["qwen3_vs_llama3_1", "llama3_1_untuned", round(pooled(q), 2), round(pooled(uni31), 2),
                 round(pooled(q) - pooled(uni31), 2), round(float(np.percentile(d, 2.5)), 2),
                 round(float(np.percentile(d, 97.5)), 2), p, ""])
    ps.append(p)
    for r, a in zip(rows, holm(np.array(ps))):
        r += [round(float(a), 4), "yes" if a < 0.05 else "no"]
    with open(OUT / "uniform_compare.csv", "w", newline="") as f:
        csv.writer(f).writerows([["model", "reference", "F1_uniform", "F1_reference", "dF1_pooled", "CI95_low", "CI95_high",
                                  "p_boot", "valid_json_uniform", "p_holm", "significant"]] + rows)
    for r in rows:
        print(*r)


def valid_json(path):
    import json
    return [bool(json.loads(l).get("valid_json")) for l in open(path)]


if __name__ == "__main__":
    main()
