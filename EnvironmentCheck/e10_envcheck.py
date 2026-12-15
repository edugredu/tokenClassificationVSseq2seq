#!/usr/bin/env python3
"""E10 software-environment check (plan: REVISION_LOG §10). Llama 3.2 3B, six CPT checkpoints, official 3-class scoring.

Families (Holm within each; separately trained runs -> seeds resampled independently, documents shared):
  ENV-T / ENV-G : same configuration trained in the current environment vs the old environment
  CPT-T / CPT-G : CPT (current environment) vs the no-CPT control (current environment: basefix TC baseline,
                  generative base-start control)
Token classification is scored as in bootstrap_stats.py (sentences mapped to documents, sentence-level gold);
generative outputs with clean decoding. Usage: python e10_envcheck.py [--paradigm tc|gen|both]
Output: e10_envcheck_<paradigm>.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import bootstrap_stats as bs

ROOT = Path("/home/gplsi/egrande/Medicamentos")
OUT = Path(__file__).resolve().parent
SEEDS = ["1234", "2025", "42"]  # order of the count caches
CFGS = [f"{c}_{e}" for c in ("cima", "fda", "cimafda") for e in ("e1", "e2")]
B = 10000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paradigm", choices=["tc", "gen", "both"], default="both")
    ap.add_argument("--paired_env", action="store_true", help="reviewer-requested deviation: ENV families pair the same seed in both environments (CPT families stay independent)")
    args = ap.parse_args()
    old = {k.replace("__", "|"): z[:, 1, 0] for k, z in np.load(OUT / "counts_cache_clean.npz").items()}  # [seed, k, doc]
    s2d, _ = bs.sentence_to_doc()
    doc_ids = [str(i) for i in range(250)]
    new = {}
    pars = ["tc", "gen"] if args.paradigm == "both" else [args.paradigm]
    for cfg in CFGS:
        if "tc" in pars:
            runs = [(ROOT / f"runs/envcheck_llama3_2_{cfg}_s{s}/brat_ann_gold", ROOT / f"runs/envcheck_llama3_2_{cfg}_s{s}/brat_ann_pred") for s in SEEDS]
            new[f"tc|{cfg}"] = np.stack([bs.counts(g, p, s2d, doc_ids)[1, 0] for g, p in runs])
        if "gen" in pars:
            G = ROOT / "Generative/modelsSeeded/envcheck/outputs"
            runs = [(G / f"final_predictions_cont_llama3_2_{cfg}_s{s}_brat_gold", G / f"final_predictions_cont_llama3_2_{cfg}_s{s}_brat_fixed") for s in SEEDS]
            new[f"gen|{cfg}"] = np.stack([bs.counts(g, p, None, doc_ids)[1, 0] for g, p in runs])
    rng = np.random.default_rng(20261214)
    W = rng.multinomial(250, np.full(250, 1 / 250), size=B).astype(np.float64)
    S = {k: rng.integers(0, 3, size=(B, 3)) for k in "ab"}

    def boot(a, arm):
        T = np.einsum("bd,skd->bsk", W, a.astype(np.float64))
        tot = np.take_along_axis(T, S[arm][:, :, None], axis=1).sum(1)
        return bs.f1(tot[:, 0], tot[:, 1], tot[:, 2]) * 100

    pooled = lambda a: float(bs.f1(*a.sum((0, 2)))) * 100
    for par in pars:
        control = old["tc|llama3_2|baseline"] if par == "tc" else old["gen|llama3_2|base_control"]
        fams = {f"ENV-{par.upper()[0]}": [(f"{c} current env", new[f"{par}|{c}"], f"{c} old env", old[f"{par}|llama3_2|{c}"]) for c in CFGS],
                f"CPT-{par.upper()[0]}": [(f"{c} current env", new[f"{par}|{c}"], "no-CPT control (current env)", control) for c in CFGS]}
        rows = []
        for fam, pairs in fams.items():
            recs, ps = [], []
            for la, a, lb, b in pairs:
                d = boot(a, "a") - boot(b, "a" if (args.paired_env and fam.startswith("ENV")) else "b")
                p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
                recs.append([fam, la, lb, round(pooled(a), 2), round(pooled(b), 2), round(pooled(a) - pooled(b), 2),
                             round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2), p])
                ps.append(p)
            for r, adj in zip(recs, bs.holm(np.array(ps))):
                rows.append(r + [round(float(adj), 4), "yes" if adj < 0.05 else "no"])
        with open(OUT / f"e10_envcheck_{par}{'_pairedenv' if args.paired_env else ''}.csv", "w", newline="") as f:
            csv.writer(f).writerows([["family", "A", "B", "F1_A", "F1_B", "dF1", "CI95_low", "CI95_high", "p_boot", "p_holm", "significant"]] + rows)
        for r in rows:
            print(*r)


if __name__ == "__main__":
    main()
