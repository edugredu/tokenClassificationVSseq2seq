"""Diagnostic (not the official pipeline): parse Salamandra's JS-like objects ({text: "...", type: "..."}) leniently,
then apply the same type normalisation + first-occurrence offset recovery as the published autofix."""
import json, re, statistics as st, sys
sys.path.insert(0, ".")
from autofix_ablation import as_set, variants, G
OBJ = re.compile(r'\{\s*"?text"?\s*:\s*"([^"]*)"\s*,\s*"?type"?\s*:\s*"([^"]*)"')
for tag in ["salamandra_7b", "qwen3_8b"]:
    off, len_ = [], []
    for s in ["1234", "2025", "42"]:
        t = {"off": [0, 0, 0], "len": [0, 0, 0]}
        for l in open(G / f"e7/outputPrompts/final_predictions_e7_{tag}_s{s}.jsonl"):
            r = json.loads(l); text = r["input"]["INPUT_TEXT"]; g = as_set(r["ground_truth"])
            lenient = [{"text": a, "type": b} for a, b in OBJ.findall(r.get("raw_response") or "")]
            for k, ents in [("off", r["fixed_entities"]), ("len", variants(lenient, text)["+type+offset"])]:
                p = as_set(ents); t[k][0] += len(p & g); t[k][1] += len(p - g); t[k][2] += len(g - p)
        f = {k: 200 * a / max(2 * a + b + c, 1) for k, (a, b, c) in t.items()}
        off.append(f["off"]); len_.append(f["len"])
    print(f"{tag}: official F1 {st.mean(off):.2f} ± {st.pstdev(off):.2f} | lenient-parse F1 {st.mean(len_):.2f} ± {st.pstdev(len_):.2f}")
