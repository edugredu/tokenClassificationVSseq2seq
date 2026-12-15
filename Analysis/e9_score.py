#!/usr/bin/env python3
"""E9 scoring and pre-registered tests (REVISION_LOG §9a): MultiCardioNER track 2, CardioCCC-es test.

Both pipelines are scored against the same document-level gold (strict span + type, FARMACO, micro P/R/F1).
Generative chunk predictions (offsets inside the chunk, after the usual alignment) are shifted back to document
offsets with e9_gen/test_map.json. Families (Holm within each):
  D2 decoding: clean vs penalized, per backbone (paired: adapters resampled jointly)
  P2 pipelines: token classification vs generative (clean), per backbone (independent seeds)
  N2 encoder: encoder vs token classification, per backbone (independent seeds)
Usage: python e9_score.py [--smoke]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/gplsi/egrande/Medicamentos")
DATA = ROOT / "Data/multicardioner"
OUT = Path(__file__).resolve().parent
SEEDS = ["42", "1234", "2025"]
B = 10000


def read_spans(path):
    out = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("T"):
                typ, s, e = line.split("\t")[1].split()[:3]
                if typ == "FARMACO":
                    out.add((typ, int(s), int(e)))
    return out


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
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    tag = "_smoke" if args.smoke else ""
    seeds = ["42"] if args.smoke else SEEDS
    docs = sorted(p.stem for p in (DATA / "e9_gold/test").glob("*.ann"))
    gold = {d: read_spans(DATA / "e9_gold/test" / f"{d}.ann") for d in docs}
    cmap = {m["chunk"]: m for m in json.load(open(DATA / "e9_gen/test_map.json"))}
    if args.smoke:  # only the first 5 test chunks were decoded
        docs = sorted({cmap[i]["doc_id"] for i in range(5)})

    def gen_pred(path):
        pred = {d: set() for d in docs}
        if not path.exists():
            return None
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            m = cmap[r["sample_id"]]
            for e in r.get("fixed_entities") or []:
                try:
                    s, t = int(e["start"]), int(e["end"])
                except (TypeError, ValueError, KeyError):
                    continue
                if s < 0 or t <= s or str(e.get("type", "")).upper() != "FARMACO":
                    continue
                if m["doc_id"] in pred:
                    pred[m["doc_id"]].add(("FARMACO", s + m["offset"], t + m["offset"]))
        return pred

    def tc_pred(run_dir):
        d0 = run_dir / "e9_pred_doc"
        if not d0.exists():
            return None
        return {d: read_spans(d0 / f"{d}.ann") for d in docs}

    def counts(pred):
        return np.array([[len(gold[d] & pred[d]), len(pred[d] - gold[d]), len(gold[d] - pred[d])] for d in docs]).T  # [k, doc]

    G = ROOT / "Generative/modelsSeeded/e9/outputs"
    R = ROOT / "runs"
    systems = {}
    for m in ("llama3_1", "llama3_2"):
        for mode in ("penalized", "clean"):
            arr = [gen_pred(G / f"e9_{m}_{mode}_s{s}{tag}.jsonl") for s in seeds]
            if all(a is not None for a in arr):
                systems[f"gen|{m}|{mode}"] = np.stack([counts(a) for a in arr])
        arr = [tc_pred(R / f"e9_tc_{m}_s{s}{tag}") for s in seeds]
        if all(a is not None for a in arr):
            systems[f"tc|{m}"] = np.stack([counts(a) for a in arr])
    arr = [tc_pred(R / f"e9_encoder_s{s}{tag}") for s in seeds]
    if all(a is not None for a in arr):
        systems["tc|encoder"] = np.stack([counts(a) for a in arr])

    summary = {}
    for n, a in systems.items():
        t = a.sum((0, 2)).astype(float)
        summary[n] = {"P": round(100 * t[0] / max(t[0] + t[1], 1), 2), "R": round(100 * t[0] / max(t[0] + t[2], 1), 2),
                      "F1": round(float(f1(*t)) * 100, 2), "gold": int(t[0] + t[2]) // len(seeds)}
        print(n, summary[n])
    json.dump(summary, open(OUT / f"e9_scores{tag}.json", "w"), indent=1)
    if args.smoke:
        return

    rng = np.random.default_rng(20261211)
    nd = len(docs)
    W = rng.multinomial(nd, np.full(nd, 1 / nd), size=B).astype(np.float64)
    S = {k: rng.integers(0, 3, size=(B, 3)) for k in ("a", "b")}

    def boot(a, idx):
        T = np.einsum("bd,skd->bsk", W, a.astype(np.float64))
        tot = np.take_along_axis(T, idx[:, :, None], axis=1).sum(1)
        return f1(tot[:, 0], tot[:, 1], tot[:, 2]) * 100

    pooled = lambda a: float(f1(*a.sum((0, 2)))) * 100
    fams = {"D2: decoding clean vs penalized (paired adapters)": [(f"gen|{m}|clean", f"gen|{m}|penalized", True) for m in ("llama3_1", "llama3_2")],
            "P2: token classification vs generative (clean)": [(f"tc|{m}", f"gen|{m}|clean", False) for m in ("llama3_1", "llama3_2")],
            "N2: encoder vs token classification": [("tc|encoder", f"tc|{m}", False) for m in ("llama3_1", "llama3_2")]}
    rows = []
    for fam, pairs in fams.items():
        recs, ps = [], []
        for a, b, paired in pairs:
            d = boot(systems[a], S["a"]) - boot(systems[b], S["a"] if paired else S["b"])
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
            recs.append([fam, a, b, round(pooled(systems[a]), 2), round(pooled(systems[b]), 2),
                         round(pooled(systems[a]) - pooled(systems[b]), 2),
                         round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2), p])
            ps.append(p)
        for r, adj in zip(recs, holm(np.array(ps))):
            rows.append(r + [round(float(adj), 4), "yes" if adj < 0.05 else "no"])
    with open(OUT / "e9_bootstrap.csv", "w", newline="") as f:
        csv.writer(f).writerows([["family", "system_a", "system_b", "F1_a", "F1_b", "dF1_pooled", "CI95_low", "CI95_high",
                                  "p_boot", "p_holm", "significant"]] + rows)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
