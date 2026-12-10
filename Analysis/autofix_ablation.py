#!/usr/bin/env python3
"""Autofix ablation for the generative runs (reviewer R2.5).

Re-scores the saved generations (raw_entities = JSON-extracted model output)
under cumulative / alternative post-processing steps, with the same strict
(type, start, end) set matching and BRAT filters as infer_entities.py + the
official evaluator:

  raw          model types and model offsets
  +type        fuzzy type normalisation only (fix_entity_type)
  +offset      offset recovery only (first occurrence of the entity text)
  +type+offset = the published "fixed" output (sanity-checked against _brat_fixed scores)
  offset=all   type norm + every occurrence of the entity text (repeated mentions)
  offset=near  type norm + occurrence closest to the model's own start offset
Also reports: retry rate, documents with no parsable JSON, hallucinated texts
(not found in input), entities whose text occurs more than once in the input.
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path("/home/gplsi/egrande/Medicamentos")
G = ROOT / "Generative/modelsSeeded"
sys.path.insert(0, str(ROOT / "Generative/Instruction"))
from infer_entities import entity_types, fix_entity_type  # noqa: E402

OUT = Path(__file__).resolve().parent
MODELS = ["llama2", "llama3", "llama3_1", "llama3_2"]
INSTR6 = {"llama2": "llama-2-7b-chat-hf-lora-optimal", "llama3": "Meta-Llama-3-8B-Instruct-lora-optimal",
          "llama3_1": "llama-3.1-8B-Instruct-lora-optimal", "llama3_2": "llama-3.2-3b-instruct-lora-optimal"}


def as_set(ents):
    out = set()
    for e in ents:
        t = str(e.get("type", "UNCLEAR"))
        try:
            s, en = int(e.get("start")), int(e.get("end"))
        except (TypeError, ValueError):
            continue
        if t.upper() not in entity_types or s < 0 or en <= s:
            continue
        out.add((t, s, en))
    return out


def occurrences(text, sub):
    i, out = text.find(sub), []
    while i >= 0:
        out.append(i)
        i = text.find(sub, i + 1)
    return out


def variants(raw, input_text):
    typed = [dict(e, type=fix_entity_type(str(e.get("type", "")))) for e in raw]
    out = {"raw": raw, "+type": typed}

    def first(ents):
        res = []
        for e in ents:
            txt = e.get("text") if isinstance(e.get("text"), str) else ""
            txt = txt.strip()
            if not txt:
                continue
            i = input_text.find(txt)
            res.append(dict(e, start=i, end=i + len(txt)) if i >= 0 else e)
        return res

    out["+offset"] = first(raw)
    out["+type+offset"] = first(typed)
    allo, near = [], []
    for e in typed:
        txt = e.get("text") if isinstance(e.get("text"), str) else ""
        txt = txt.strip()
        if not txt:
            continue
        occ = occurrences(input_text, txt)
        if not occ:
            allo.append(e)
            near.append(e)
            continue
        allo += [dict(e, start=i, end=i + len(txt)) for i in occ]
        try:
            ms = int(e.get("start"))
        except (TypeError, ValueError):
            ms = occ[0]
        i = min(occ, key=lambda o: abs(o - ms))
        near.append(dict(e, start=i, end=i + len(txt)))
    out["offset=all"] = allo
    out["offset=near"] = near
    return out


def score(path):
    rows = [json.loads(l) for l in open(path)]
    tot = {k: [0, 0, 0] for k in ["raw", "+type", "+offset", "+type+offset", "offset=all", "offset=near"]}
    stats = dict(n=len(rows), retry=0, no_json=0, ents=0, halluc=0, repeated=0)
    for r in rows:
        text = r["input"].get("INPUT_TEXT", "")
        gold = as_set(r["ground_truth"])
        stats["retry"] += bool(r.get("retry_used"))
        stats["no_json"] += not r.get("valid_json")
        for e in r["raw_entities"]:
            txt = e.get("text") if isinstance(e.get("text"), str) else ""
            txt = txt.strip()
            stats["ents"] += 1
            n_occ = len(occurrences(text, txt)) if txt else 0
            stats["halluc"] += n_occ == 0
            stats["repeated"] += n_occ > 1
        for k, ents in variants(r["raw_entities"], text).items():
            p = as_set(ents)
            tot[k][0] += len(p & gold)
            tot[k][1] += len(p - gold)
            tot[k][2] += len(gold - p)
    f1 = {k: 200 * tp / max(2 * tp + fp + fn, 1) for k, (tp, fp, fn) in tot.items()}
    return f1, stats


def systems():
    for m in MODELS:
        yield m, "instruct6", [G / f"outputPrompts/final_predictions_{INSTR6[m]}_s{s}.jsonl" for s in "123"]
        yield m, "base_control", [G / f"base_control/outputPrompts/final_predictions_base_{m}_s{s}.jsonl" for s in ["1234", "2025", "42"]]
        yield m, "instruct30", [G / f"instruct30/outputPrompts/final_predictions_instr30_{m}_s{s}.jsonl" for s in ["1234", "2025", "42"]]
        for c in ["cima", "fda", "cimafda"]:
            for e in ["e1", "e2"]:
                yield m, f"{c}_{e}", [G / f"continual/outputPrompts/final_predictions_cont_{m}_{c}_{e}_s{s}.jsonl"
                                      for s in ["1234", "2025", "42"]]


def main():
    ref = json.load(open(OUT / "recomputed.json"))
    keys = ["raw", "+type", "+offset", "+type+offset", "offset=all", "offset=near"]
    out_rows, bad = [], []
    for m, cfg, files in systems():
        res = [score(f) for f in files]
        f1 = {k: st.mean(r[0][k] for r in res) for k in keys}
        s = {k: sum(r[1][k] for r in res) for k in res[0][1]}
        out_rows.append([m, cfg] + [round(f1[k], 2) for k in keys] +
                        [round(100 * s["retry"] / s["n"], 1), round(100 * s["no_json"] / s["n"], 1),
                         round(100 * s["halluc"] / max(s["ents"], 1), 1), round(100 * s["repeated"] / max(s["ents"], 1), 1)])
        if cfg[-2:] in ("e1", "e2"):
            exp = st.mean(r["official_fixed_f1"] for r in ref["gen_cont"][f"{m}_{cfg}"].values()) * 100
            if abs(exp - f1["+type+offset"]) > 0.05:
                bad.append((m, cfg, round(exp, 2), round(f1["+type+offset"], 2)))
        print(m, cfg, {k: round(v, 2) for k, v in f1.items()}, flush=True)
    hdr = ["model", "config"] + [f"F1[{k}]" for k in keys] + ["retry_%", "no_json_%", "halluc_text_%", "repeated_text_%"]
    with open(OUT / "autofix_ablation.csv", "w", newline="") as f:
        csv.writer(f).writerows([hdr] + out_rows)
    print("SANITY (+type+offset vs official fixed F1):", "all match" if not bad else bad)


if __name__ == "__main__":
    main()
