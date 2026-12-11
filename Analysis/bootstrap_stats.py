#!/usr/bin/env python3
"""Document-level hierarchical bootstrap for all PharmaCoNER comparisons (R2.4, R1.3).

Scoring reproduces the official PharmaCoNER evaluator (strict set match of
(type, start, end) per file, micro-averaged). Token-classification files are
per sentence; sentences are mapped back to their 250 clinical cases so that
both paradigms are resampled by clinical document.

Each bootstrap replicate resamples (i) the 250 test documents with replacement
(shared by the two systems being compared: paired design) and (ii) the 3 seeds
of each system with replacement. The statistic is the seed-pooled micro-F1
difference. Two-sided p = 2 * min(P(d<=0), P(d>=0)); Holm within each family.

Outputs: bootstrap_results.csv, per_type_scores.csv, bootstrap_report.md
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("/home/gplsi/egrande/Medicamentos")
OUT = Path(__file__).resolve().parent
G = ROOT / "Generative/modelsSeeded"
MODELS = ["llama2", "llama3", "llama3_1", "llama3_2"]
CORPORA = ["cima", "fda", "cimafda"]
TYPES = ["NORMALIZABLES", "NO_NORMALIZABLES", "PROTEINAS", "UNCLEAR"]
SEEDS = ["1234", "2025", "42"]
INSTR6 = {"llama2": "llama-2-7b-chat-hf-lora-optimal", "llama3": "Meta-Llama-3-8B-Instruct-lora-optimal",
          "llama3_1": "llama-3.1-8B-Instruct-lora-optimal", "llama3_2": "llama-3.2-3b-instruct-lora-optimal"}


def read_ann(path):
    out = set()
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if line.startswith("T"):
            try:
                tag, s, e = line.split("\t")[1].split()[:3]
            except ValueError:
                continue
            out.add((tag, int(s), int(e)))
    return out


POOL = ThreadPoolExecutor(64)  # NFS latency-bound: read many small files concurrently


def sentence_to_doc():
    from datasets import load_dataset
    ds = load_dataset("PlanTL-GOB-ES/pharmaconer")["test"]
    docs = {}
    for l in open(G / f"outputPrompts/final_predictions_{INSTR6['llama3_2']}_s1.jsonl"):
        d = json.loads(l)
        docs[str(d["sample_id"])] = re.sub(r"\s+", "", d["input"]["INPUT_TEXT"])
    mapping, prev = {}, None
    for ex in ds:
        s = "".join(ex["tokens"])
        hits = [k for k, t in docs.items() if s in t]
        if len(hits) == 1 or (hits and prev not in hits):
            prev = hits[0]
        mapping[str(ex["id"])] = prev
    assert len(set(mapping.values())) == 250
    return mapping, sorted(docs, key=int)


def counts(gold_dir, pred_dir, unit_map, doc_ids):
    """Per-document tp/fp/fn arrays, overall and per entity type: [unclear_kept|dropped, type|total, k, doc]."""
    idx = {d: i for i, d in enumerate(doc_ids)}
    arr = np.zeros((2, len(TYPES) + 1, 3, len(doc_ids)), dtype=np.int64)
    files = sorted({p.stem for p in gold_dir.glob("*.ann")} & {p.stem for p in pred_dir.glob("*.ann")})
    golds = POOL.map(read_ann, [gold_dir / f"{f}.ann" for f in files])
    preds = POOL.map(read_ann, [pred_dir / f"{f}.ann" for f in files])
    for f, g0, p0 in zip(files, golds, preds):  # official evaluator scores the intersection
        d = idx[unit_map[f] if unit_map else f.removeprefix("doc_")]  # generative files: doc_<sample_id>.ann
        for v, (g, p) in enumerate([(g0, p0), ({x for x in g0 if x[0] != "UNCLEAR"}, {x for x in p0 if x[0] != "UNCLEAR"})]):
            for k, sset in enumerate([g & p, p - g, g - p]):
                arr[v, 0, k, d] += len(sset)
                for t, _, _ in sset:
                    arr[v, 1 + TYPES.index(t), k, d] += 1
    return arr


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
    ap.add_argument("--drop_unclear", action="store_true")
    ap.add_argument("--decoding", choices=["penalized", "clean"], default="penalized",
                    help="generative outputs: published penalized decoding, or E5/E6 clean decoding (modelsSeeded/nopenalty)")
    ap.add_argument("--common_gold", action="store_true",
                    help="count the entities missing from the sentence-level TC gold as TC false negatives (same gold as generation)")
    ap.add_argument("--rebuild", action="store_true", help="re-read all .ann files instead of the counts cache")
    args = ap.parse_args()
    tag = ("_clean" if args.decoding == "clean" else "") + ("_noUNCLEAR" if args.drop_unclear else "") + \
          ("_commongold" if args.common_gold else "")
    rng = np.random.default_rng(20261203)

    systems = {}
    cache_file = OUT / ("counts_cache_clean.npz" if args.decoding == "clean" else "counts_cache.npz")
    s2d, doc_ids = sentence_to_doc()
    if cache_file.exists() and not args.rebuild:
        z = np.load(cache_file)
        systems = {k.replace("__", "|"): (k.split("__")[0], z[k]) for k in z.files}
    else:
        if args.decoding == "clean" and (OUT / "counts_cache.npz").exists():  # token-classification counts are decoding-independent
            z = np.load(OUT / "counts_cache.npz")
            systems = {k.replace("__", "|"): ("tc", z[k]) for k in z.files if k.startswith("tc__")}
    doc_ids = [str(i) for i in range(250)]

    def add(name, paradigm, runs):
        if name in systems:
            return
        arrs = [counts(gd, pd, s2d if paradigm == "tc" else None, doc_ids) for gd, pd in runs]
        assert len(arrs) == 3, name
        systems[name] = (paradigm, np.stack(arrs))  # [seed, unclear_variant, type, k, doc]
        print("loaded", name, flush=True)

    tc_run = lambda lab, s: (ROOT / f"runs/{lab}_s{s}/brat_ann_gold", ROOT / f"runs/{lab}_s{s}/brat_ann_pred")
    gen_run = lambda d, lab, s: (G / f"{d}/final_predictions_{lab}_s{s}_brat_gold", G / f"{d}/final_predictions_{lab}_s{s}_brat_fixed")
    if args.decoding == "clean":  # same adapters, clean decoding outputs (labels renamed in nopenalty_runs.txt)
        _ren = {v: f"instr6_{k}" for k, v in INSTR6.items()}
        gen_run = lambda d, lab, s: (G / f"nopenalty/final_predictions_{_ren.get(lab, lab)}_s{s}_brat_gold",
                                     G / f"nopenalty/final_predictions_{_ren.get(lab, lab)}_s{s}_brat_fixed")
    for m in MODELS:
        add(f"tc|{m}|baseline", "tc", [tc_run("basefix_llama3_2" if m == "llama3_2" else f"base_{m}", s) for s in SEEDS])
        add(f"gen|{m}|base_control", "gen", [gen_run("base_control/outputPrompts", f"base_{m}", s) for s in SEEDS])
        add(f"gen|{m}|instruct30", "gen", [gen_run("instruct30/outputPrompts", f"instr30_{m}", s) for s in SEEDS])
        add(f"gen|{m}|instruct6", "gen", [gen_run("outputPrompts", INSTR6[m], s) for s in ["1", "2", "3"]])
        for c in CORPORA:
            for e in ["e1", "e2"]:
                add(f"tc|{m}|{c}_{e}", "tc", [tc_run(f"{m}_{c}_{e}", s) for s in SEEDS])
                add(f"gen|{m}|{c}_{e}", "gen", [gen_run("continual/outputPrompts", f"cont_{m}_{c}_{e}", s) for s in SEEDS])
    add("tc|encoder|roberta_bio_clin", "tc", [tc_run("encoder_roberta_bio_clin_es", s) for s in SEEDS])
    if args.decoding == "clean":  # E7 new backbones (no CPT): TC + generative from the base checkpoint
        for nb in ["qwen3_8b", "salamandra_7b"]:
            add(f"tc|{nb}|baseline", "tc", [tc_run(f"e7_{nb}", s) for s in SEEDS])
            add(f"gen|{nb}|base_control", "gen", [(G / f"e7/outputPrompts/final_predictions_e7_{nb}_s{s}_brat_gold",
                                                   G / f"e7/outputPrompts/final_predictions_e7_{nb}_s{s}_brat_fixed") for s in SEEDS])
    np.savez_compressed(cache_file, **{k.replace("|", "__"): v[1] for k, v in systems.items()})
    if args.common_gold:  # per-document, per-type gold entities present in the document-level gold but not in the TC gold
        ref_gen = systems["gen|llama3_1|base_control"][1][0]   # [variant, type, k, doc], seed 0 (gold is seed-independent)
        ref_tc = systems["tc|llama3_1|baseline"][1][0]
        missing = (ref_gen[:, :, 0] + ref_gen[:, :, 2]) - (ref_tc[:, :, 0] + ref_tc[:, :, 2])  # [variant, type, doc]
        assert missing.min() >= 0, "TC gold is not a subset of the generative gold"
        for k, (par, a) in list(systems.items()):
            if par == "tc":
                a = a.copy()
                a[:, :, :, 2, :] += missing[None]
                systems[k] = (par, a)
        print("common gold: added", int(missing[0, 0].sum()), "TC false negatives per seed", flush=True)
    v = 1 if args.drop_unclear else 0
    systems = {k: (par, a[:, v]) for k, (par, a) in systems.items()}  # -> [seed, type, k, doc]

    # ---- point estimates (mean over seeds of per-seed micro scores, as in the paper) + per type
    point, type_rows = {}, []
    for name, (_, a) in systems.items():
        tot = a[:, 0].sum(-1)  # [seed, k]
        p = tot[:, 0] / np.maximum(tot[:, 0] + tot[:, 1], 1)
        r = tot[:, 0] / np.maximum(tot[:, 0] + tot[:, 2], 1)
        f = f1(tot[:, 0], tot[:, 1], tot[:, 2])
        point[name] = (p.mean() * 100, r.mean() * 100, f.mean() * 100, f.std() * 100)
        for ti, t in enumerate(TYPES):
            tt = a[:, 1 + ti].sum(-1)
            if tt[:, 0].sum() + tt[:, 2].sum() == 0:
                continue
            type_rows.append([name, t, round(float(f1(tt[:, 0], tt[:, 1], tt[:, 2]).mean() * 100), 2),
                              round(float((tt[:, 0] / np.maximum(tt[:, 0] + tt[:, 1], 1)).mean() * 100), 2),
                              round(float((tt[:, 0] / np.maximum(tt[:, 0] + tt[:, 2], 1)).mean() * 100), 2),
                              int(tt[0, 0] + tt[0, 2])])

    # ---- comparisons
    fam = defaultdict(list)
    for m in MODELS:
        for c in CORPORA:
            for e in ["e1", "e2"]:
                fam["G1: generative CPT vs base control"].append((f"gen|{m}|{c}_{e}", f"gen|{m}|base_control"))
                fam["T1: token-cls CPT vs matched baseline"].append((f"tc|{m}|{c}_{e}", f"tc|{m}|baseline"))
        fam["C1: controls"] += [(f"gen|{m}|instruct30", f"gen|{m}|base_control"),
                                (f"gen|{m}|instruct6", f"gen|{m}|instruct30")]
    # Prespecified (no selection on test F1): paradigm gap without CPT for every backbone; new backbones and the
    # encoder against a fixed reference (Llama 3.1 8B, the most recent Llama of comparable size).
    for m in MODELS + ["qwen3_8b", "salamandra_7b"]:
        if f"tc|{m}|baseline" in systems:
            fam["P1: paradigm, no CPT"].append((f"tc|{m}|baseline", f"gen|{m}|base_control"))
    if "tc|salamandra_7b|baseline" in systems:
        fam["N1: backbones vs Llama 3.1 and encoder"] = [
            ("tc|salamandra_7b|baseline", "tc|llama3_1|baseline"), ("tc|qwen3_8b|baseline", "tc|llama3_1|baseline"),
            ("gen|qwen3_8b|base_control", "gen|llama3_1|base_control"),
            ("tc|encoder|roberta_bio_clin", "tc|llama3_1|baseline"),
            ("tc|encoder|roberta_bio_clin", "tc|salamandra_7b|baseline")]

    n_docs = len(doc_ids)
    W_chunks = [rng.multinomial(n_docs, np.full(n_docs, 1 / n_docs), size=min(1000, args.B - i)).astype(np.float64)
                for i in range(0, args.B, 1000)]

    def boot(name):
        a = systems[name][1][:, 0].astype(np.float64)  # [seed, k, doc]
        S = rng.integers(0, 3, size=(args.B, 3))
        out, i0 = [], 0
        for W in W_chunks:
            T = np.einsum("bd,skd->bsk", W, a)  # per-seed totals under doc resample
            Ssub = S[i0:i0 + len(W)]
            tot = np.take_along_axis(T, Ssub[:, :, None], axis=1).sum(1)  # [b, k]
            out.append(f1(tot[:, 0], tot[:, 1], tot[:, 2]))
            i0 += len(W)
        return np.concatenate(out) * 100

    cache, rows = {}, []
    for fname, pairs in fam.items():
        ps, recs = [], []
        for a, b in pairs:
            for n in (a, b):
                if n not in cache:
                    cache[n] = boot(n)
            d = cache[a] - cache[b]
            pooled = lambda n: float(f1(*systems[n][1][:, 0].sum((0, 2))) * 100)
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / args.B)
            recs.append([fname, a, b, round(point[a][2], 2), round(point[b][2], 2), round(point[a][2] - point[b][2], 2),
                         round(pooled(a) - pooled(b), 2), round(pooled(a), 2), round(pooled(b), 2), round(float(np.percentile(d, 2.5)), 2),
                         round(float(np.percentile(d, 97.5)), 2), p])
            ps.append(p)
        for r, adj in zip(recs, holm(np.array(ps))):
            rows.append(r + [round(float(adj), 4), "yes" if adj < 0.05 else "no"])

    hdr = ["family", "system_a", "system_b", "F1_a", "F1_b", "dF1_mean_of_seeds", "dF1_pooled", "F1_a_pooled", "F1_b_pooled",
           "CI95_low", "CI95_high", "p_boot", "p_holm", "significant"]
    with open(OUT / f"bootstrap_results{tag}.csv", "w", newline="") as f:
        csv.writer(f).writerows([hdr] + rows)
    with open(OUT / f"per_type_scores{tag}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["system", "type", "F1", "P", "R", "gold_count"]] + type_rows)

    rep = [f"# Bootstrap report{tag}", "",
           f"B = {args.B}; hierarchical (250 documents x 3 seeds); paired documents; Holm within family. "
           f"UNCLEAR {'excluded (official 3-class PharmaCoNER scoring)' if args.drop_unclear else 'included (4-class scoring)'}.", ""]
    for fname in fam:
        rep += [f"## {fname}", "", "| A | B | F1 A | F1 B | ΔF1 | 95% CI | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for r in rows:
            if r[0] == fname:
                rep.append(f"| {r[1]} | {r[2]} | {r[7]:.2f} | {r[8]:.2f} | {r[6]:+.2f} | [{r[9]:+.2f}, {r[10]:+.2f}] | "
                           f"{r[12]:.4f}{' *' if r[13] == 'yes' else ''} |")
        rep.append("")
    (OUT / f"bootstrap_report{tag}.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))

    # sanity: point estimates must match the official evaluator logs (UNCLEAR included)
    if not args.drop_unclear and args.decoding == "penalized":
        ref = json.load(open(OUT / "recomputed.json"))
        bad = []
        for m in MODELS:
            for c in CORPORA:
                for e in ["e1", "e2"]:
                    exp = np.mean([r["f1"] for r in ref["tc"][f"{m}_{c}_{e}"].values()]) * 100
                    if abs(exp - point[f"tc|{m}|{c}_{e}"][2]) > 0.02:
                        bad.append((f"tc {m}_{c}_{e}", exp, point[f"tc|{m}|{c}_{e}"][2]))
                    exp = np.mean([r["official_fixed_f1"] for r in ref["gen_cont"][f"{m}_{c}_{e}"].values()]) * 100
                    if abs(exp - point[f"gen|{m}|{c}_{e}"][2]) > 0.02:
                        bad.append((f"gen {m}_{c}_{e}", exp, point[f"gen|{m}|{c}_{e}"][2]))
        print("\nSANITY vs official logs:", "all match" if not bad else bad)


if __name__ == "__main__":
    main()
