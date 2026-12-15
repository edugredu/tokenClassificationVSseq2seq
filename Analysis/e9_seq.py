#!/usr/bin/env python3
"""Reviewer-requested sensitivity (AI review 6, M3; post hoc) on CardioCCC: sequential (occurrence-aware) alignment
of generative outputs within each chunk, shifted to document offsets, scored as in e9_score.py.
Re-tests P2 (token classification vs generation, clean) and reports the paired sequential-vs-first contrast.
Output: e9_seq.csv"""
import csv
import json
from pathlib import Path

import numpy as np

from autofix_ablation import occurrences
from e9_score import read_spans, f1, holm, ROOT, DATA, OUT, SEEDS, B


def seq_spans(r):
    text, seen, out = r["input"]["INPUT_TEXT"], {}, []
    for e in r.get("fixed_entities") or []:
        if str(e.get("type", "")).upper() != "FARMACO":
            continue
        txt = e.get("text").strip() if isinstance(e.get("text"), str) else ""
        occ = occurrences(text, txt) if txt else []
        if not occ:
            try:
                s, t = int(e["start"]), int(e["end"])
            except (TypeError, ValueError, KeyError):
                continue
            out.append((s, t)); continue
        i = occ[min(seen.get(txt, 0), len(occ) - 1)]
        seen[txt] = seen.get(txt, 0) + 1
        out.append((i, i + len(txt)))
    return out


def first_spans(r):
    out = []
    for e in r.get("fixed_entities") or []:
        try:
            s, t = int(e["start"]), int(e["end"])
        except (TypeError, ValueError, KeyError):
            continue
        if s >= 0 and t > s and str(e.get("type", "")).upper() == "FARMACO":
            out.append((s, t))
    return out


def main():
    docs = sorted(p.stem for p in (DATA / "e9_gold/test").glob("*.ann"))
    gold = {d: read_spans(DATA / "e9_gold/test" / f"{d}.ann") for d in docs}
    cmap = {m["chunk"]: m for m in json.load(open(DATA / "e9_gen/test_map.json"))}
    G = ROOT / "Generative/modelsSeeded/e9/outputs"

    def gen_counts(path, rule):
        pred = {d: set() for d in docs}
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            m = cmap[r["sample_id"]]
            for s, t in rule(r):
                if s >= 0 and t > s:
                    pred[m["doc_id"]].add(("FARMACO", s + m["offset"], t + m["offset"]))
        return np.array([[len(gold[d] & pred[d]), len(pred[d] - gold[d]), len(gold[d] - pred[d])] for d in docs]).T

    def tc_counts(run):
        pred = {d: read_spans(run / "e9_pred_doc" / f"{d}.ann") for d in docs}
        return np.array([[len(gold[d] & pred[d]), len(pred[d] - gold[d]), len(gold[d] - pred[d])] for d in docs]).T

    rng = np.random.default_rng(20261215)
    nd = len(docs)
    W = rng.multinomial(nd, np.full(nd, 1 / nd), size=B).astype(np.float64)
    S = {k: rng.integers(0, 3, size=(B, 3)) for k in "ab"}

    def boot(a, idx):
        T = np.einsum("bd,skd->bsk", W, a.astype(np.float64))
        tot = np.take_along_axis(T, idx[:, :, None], axis=1).sum(1)
        return f1(tot[:, 0], tot[:, 1], tot[:, 2]) * 100

    pooled = lambda a: float(f1(*a.sum((0, 2)))) * 100
    fams = {"P2-seq": [], "A2": []}
    for m in ("llama3_1", "llama3_2"):
        files = [G / f"e9_{m}_clean_s{s}.jsonl" for s in SEEDS]
        first = np.stack([gen_counts(f, first_spans) for f in files])
        seq = np.stack([gen_counts(f, seq_spans) for f in files])
        tc = np.stack([tc_counts(ROOT / f"runs/e9_tc_{m}_s{s}") for s in SEEDS])
        for fam, a, b, la, lb, paired in (("P2-seq", tc, seq, f"tc|{m}", f"gen|{m}|clean|seq", False),
                                          ("A2", seq, first, f"gen|{m}|clean|seq", f"gen|{m}|clean|first", True)):
            d = boot(a, S["a"]) - boot(b, S["a"] if paired else S["b"])
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
            fams[fam].append([fam, la, lb, round(pooled(a), 2), round(pooled(b), 2), round(pooled(a) - pooled(b), 2),
                              round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2), p])
    rows = []
    for recs in fams.values():
        for r, adj in zip(recs, holm(np.array([x[-1] for x in recs]))):
            rows.append(r + [round(float(adj), 4), "yes" if adj < 0.05 else "no"])
    with open(OUT / "e9_seq.csv", "w", newline="") as f:
        csv.writer(f).writerows([["family", "A", "B", "F1_A", "F1_B", "dF1", "CI95_low", "CI95_high", "p_boot", "p_holm", "significant"]] + rows)
    for r in rows:
        print(*r)


if __name__ == "__main__":
    main()
