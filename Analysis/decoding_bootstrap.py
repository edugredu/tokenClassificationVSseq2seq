#!/usr/bin/env python3
"""Paired bootstrap for the decoding contrast (clean vs penalized) on identical adapters.

Each replicate resamples the 250 test documents (shared by both arms) and the 3 seeds. Because both arms decode
the SAME trained adapters, the seed (adapter) index is resampled jointly: the same adapters enter both arms; statistic = difference in seed-pooled micro-F1. Two-sided p = min(1, 2*min(P(d<=0),
P(d>=0)) + 1/B); Holm within the family. Family (prespecified): for each Llama backbone, the base-start control and
the six continually pretrained checkpoints (4 x 7 = 28 comparisons). Official 3-class scoring by default.

Uses the cached counts of bootstrap_stats.py (counts_cache.npz = penalized, counts_cache_clean.npz = clean).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
MODELS = ["llama2", "llama3", "llama3_1", "llama3_2"]
CFGS = ["base_control"] + [f"{c}_{e}" for c in ("cima", "fda", "cimafda") for e in ("e1", "e2")]


def f1(tp, fp, fn):
    return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--four_class", action="store_true")
    args = ap.parse_args()
    v = 0 if args.four_class else 1
    rng = np.random.default_rng(20261210)
    load = lambda f: {k.replace("__", "|"): z[:, v, 0] for k, z in np.load(OUT / f).items()}  # [seed, k, doc]
    pen, clean = load("counts_cache.npz"), load("counts_cache_clean.npz")
    n_docs = 250
    W = rng.multinomial(n_docs, np.full(n_docs, 1 / n_docs), size=args.B).astype(np.float64)
    S0 = rng.integers(0, 3, size=(args.B, 3))
    S = {"a": S0, "b": S0}  # paired adapters (both caches store seeds in the order 1234, 2025, 42)

    def boot(a, arm):
        T = np.einsum("bd,skd->bsk", W, a.astype(np.float64))
        tot = np.take_along_axis(T, S[arm][:, :, None], axis=1).sum(1)
        return f1(tot[:, 0], tot[:, 1], tot[:, 2]) * 100

    pooled = lambda a: float(f1(*a.sum((0, 2))) * 100)
    rows, ps = [], []
    for m in MODELS:
        for c in CFGS:
            n = f"gen|{m}|{c}"
            d = boot(clean[n], "a") - boot(pen[n], "b")
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / args.B)
            rows.append([n, round(pooled(clean[n]), 2), round(pooled(pen[n]), 2),
                         round(pooled(clean[n]) - pooled(pen[n]), 2),
                         round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2), p])
            ps.append(p)
    for r, a in zip(rows, holm(np.array(ps))):
        r += [round(float(a), 4), "yes" if a < 0.05 else "no"]
    tag = "_4class" if args.four_class else ""
    with open(OUT / f"decoding_bootstrap{tag}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["system", "F1_clean", "F1_penalized", "dF1_pooled", "CI95_low", "CI95_high",
                                  "p_boot", "p_holm", "significant"]] + rows)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
