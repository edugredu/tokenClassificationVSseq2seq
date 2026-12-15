#!/usr/bin/env python3
"""Diagnostics of generative outputs reported in the paper (official 3-class scoring, seed-pooled over 3 seeds).

1. Post-processing decomposition for clean and penalized decoding (same adapters):
   raw (generated offsets and labels), +type only, +offset only, +type+offset (= scored pipeline), all occurrences.
2. Output validity: valid JSON, truncated output (no closing bracket), labels spelled exactly.
3. Failed documents: gold-entity counts of documents without valid JSON vs with valid JSON.
4. Penalized decoding, base start vs continually pretrained checkpoint: valid JSON and F1 restricted to documents
   that both systems parse (tests whether the apparent CPT gain comes from fewer format failures).
Output: generative_diagnostics.json and a printed summary.
"""
import json
import statistics as st
import sys

sys.path.insert(0, ".")
from autofix_ablation import as_set, variants, occurrences, fix_entity_type, G  # noqa: E402

VALID = {"PROTEINAS", "NORMALIZABLES", "NO_NORMALIZABLES", "UNCLEAR"}
SEEDS = ["1234", "2025", "42"]
PAIRS = [("llama3", "fda_e1"), ("llama3_1", "fda_e1"), ("llama3_2", "cimafda_e1")]


def drop_unclear(s):
    return {x for x in s if x[0] != "UNCLEAR"}


def load(path):
    return [json.loads(l) for l in open(path)]


def f1(t):
    return 200 * t[0] / max(2 * t[0] + t[1] + t[2], 1)


def sequential(raw, text):
    """Occurrence-aware one-to-one alignment: the n-th generated mention of a string goes to its n-th verbatim
    occurrence (gold-independent); surplus repeats keep the last occurrence; non-verbatim strings keep their offsets."""
    res, seen = [], {}
    for e in raw:
        txt = e.get("text").strip() if isinstance(e.get("text"), str) else ""
        if not txt:
            continue
        e = dict(e, type=fix_entity_type(str(e.get("type", ""))))
        occ = occurrences(text, txt)
        if not occ:
            res.append(e)
            continue
        i = occ[min(seen.get(txt, 0), len(occ) - 1)]
        seen[txt] = seen.get(txt, 0) + 1
        res.append(dict(e, start=i, end=i + len(txt)))
    return res


def nonverbatim_tp(raw, text, gold):
    """Entities whose generated string does not occur verbatim (they keep generated offsets) but still match gold."""
    n = tp = 0
    for e in raw:
        txt = e.get("text").strip() if isinstance(e.get("text"), str) else ""
        if not txt or occurrences(text, txt):
            continue
        n += 1
        tp += bool(drop_unclear(as_set([dict(e, type=fix_entity_type(str(e.get("type", ""))))])) & gold)
    return n, tp


def decompose(files):
    keys = ["raw", "+type", "+offset", "+type+offset", "offset=all", "offset=near", "offset=seq"]
    nv = [0, 0]
    tot = {k: [0, 0, 0] for k in keys}
    n = valid = trunc = ents = goodlab = 0
    gold_failed, gold_ok = [], []
    for path in files:
        for r in load(path):
            n += 1
            g = drop_unclear(as_set(r["ground_truth"]))
            ok = bool(r.get("valid_json"))
            valid += ok
            trunc += (not ok) and "]" not in (r.get("raw_response") or "")
            (gold_ok if ok else gold_failed).append(len(g))
            for e in r["raw_entities"]:
                ents += 1
                goodlab += isinstance(e.get("type"), str) and e.get("type") in VALID
            v = variants(r["raw_entities"], r["input"]["INPUT_TEXT"])
            v["offset=seq"] = sequential(r["raw_entities"], r["input"]["INPUT_TEXT"])
            a, b = nonverbatim_tp(r["raw_entities"], r["input"]["INPUT_TEXT"], g)
            nv[0] += a; nv[1] += b
            for k in keys:
                p = drop_unclear(as_set(v[k]))
                tot[k][0] += len(p & g); tot[k][1] += len(p - g); tot[k][2] += len(g - p)
    med = lambda x: st.median(x) if x else None
    return {**{f"F1_{k}": round(f1(t), 2) for k, t in tot.items()},
            "valid_json": round(100 * valid / n, 1), "truncated": round(100 * trunc / n, 1),
            "labels_ok": round(100 * goodlab / max(ents, 1), 1),
            "nonverbatim_preds": nv[0], "nonverbatim_tp": nv[1],
            "failed_docs": len(gold_failed), "median_gold_failed": med(gold_failed), "median_gold_ok": med(gold_ok)}


def joint_valid(files_a, files_b):
    """F1 of A and B on documents where both outputs are valid JSON (seed-pooled; same seed index paired)."""
    ta, tb, nd, va, vb = [0, 0, 0], [0, 0, 0], 0, 0, 0
    for fa, fb in zip(files_a, files_b):
        ra = {r["sample_id"]: r for r in load(fa)}
        rb = {r["sample_id"]: r for r in load(fb)}
        for sid in ra:
            a, b = ra[sid], rb[sid]
            va += bool(a.get("valid_json")); vb += bool(b.get("valid_json"))
            if not (a.get("valid_json") and b.get("valid_json")):
                continue
            nd += 1
            g = drop_unclear(as_set(a["ground_truth"]))
            for r, t in ((a, ta), (b, tb)):
                p = drop_unclear(as_set(r["fixed_entities"]))
                t[0] += len(p & g); t[1] += len(p - g); t[2] += len(g - p)
    n = 250 * len(files_a)
    return {"valid_base": round(100 * va / n, 1), "valid_cpt": round(100 * vb / n, 1), "joint_docs": nd,
            "F1_base_joint": round(f1(ta), 2), "F1_cpt_joint": round(f1(tb), 2), "delta_joint": round(f1(tb) - f1(ta), 2)}


def main():
    out = {"decomposition": {}, "penalized_cpt_vs_base": {}}
    systems = [(f"base_{m}", f"base_control/outputPrompts/final_predictions_base_{m}") for m, _ in PAIRS] + \
              [(f"cont_{m}_{c}", f"continual/outputPrompts/final_predictions_cont_{m}_{c}") for m, c in PAIRS]
    for lab, pen in systems:
        for dec, files in (("penalized", [G / f"{pen}_s{s}.jsonl" for s in SEEDS]),
                           ("clean", [G / f"nopenalty/final_predictions_{lab}_s{s}.jsonl" for s in SEEDS])):
            out["decomposition"][f"{lab}|{dec}"] = decompose(files)
            print(lab, dec, out["decomposition"][f"{lab}|{dec}"], flush=True)
    for m, c in PAIRS:
        base = [G / f"base_control/outputPrompts/final_predictions_base_{m}_s{s}.jsonl" for s in SEEDS]
        cpt = [G / f"continual/outputPrompts/final_predictions_cont_{m}_{c}_s{s}.jsonl" for s in SEEDS]
        out["penalized_cpt_vs_base"][f"{m}|{c}"] = joint_valid(base, cpt)
        print(m, c, out["penalized_cpt_vs_base"][f"{m}|{c}"], flush=True)
    json.dump(out, open("generative_diagnostics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
