"""E5: clean decoding (no repetition penalty / no-repeat-ngram / no retry) vs published penalized decoding,
same adapters. Reports F1 (published pipeline), F1 without type normalisation, F1 with all-occurrence
alignment, valid-JSON %, truncated-output %, and % of raw labels spelled exactly."""
import json, statistics as st, sys
sys.path.insert(0, ".")
from autofix_ablation import as_set, variants, G
VALID = {"PROTEINAS", "NORMALIZABLES", "NO_NORMALIZABLES", "UNCLEAR"}
S = ["1234", "2025", "42"]
def stats(files):
    out = []
    for f in files:
        tot = {"pub": [0,0,0], "notype": [0,0,0], "all": [0,0,0]}; n = valid = trunc = ents = goodlab = 0
        for l in open(f):
            r = json.loads(l); n += 1; text = r["input"]["INPUT_TEXT"]; g = as_set(r["ground_truth"])
            valid += bool(r.get("valid_json")); trunc += (not r.get("valid_json")) and "]" not in (r.get("raw_response") or "")
            for e in r["raw_entities"]:
                ents += 1; goodlab += isinstance(e.get("type"), str) and e.get("type") in VALID
            v = variants(r["raw_entities"], text)
            for k, ee in [("pub", r["fixed_entities"]), ("notype", v["+offset"]), ("all", v["offset=all"])]:
                p = as_set(ee); tot[k][0] += len(p & g); tot[k][1] += len(p - g); tot[k][2] += len(g - p)
        f1 = {k: 200*a/max(2*a+b+c, 1) for k, (a, b, c) in tot.items()}
        out.append(dict(F1=f1["pub"], F1_notype=f1["notype"], F1_all=f1["all"], valid=100*valid/n, trunc=100*trunc/n, lab=100*goodlab/max(ents,1)))
    return {k: (st.mean(o[k] for o in out), st.pstdev(o[k] for o in out)) for k in out[0]}
SYS = [("base_llama2", "base_control/outputPrompts/final_predictions_base_llama2"),
       ("base_llama3", "base_control/outputPrompts/final_predictions_base_llama3"),
       ("base_llama3_1", "base_control/outputPrompts/final_predictions_base_llama3_1"),
       ("base_llama3_2", "base_control/outputPrompts/final_predictions_base_llama3_2"),
       ("cont_llama2_cima_e1", "continual/outputPrompts/final_predictions_cont_llama2_cima_e1"),
       ("cont_llama3_fda_e1", "continual/outputPrompts/final_predictions_cont_llama3_fda_e1"),
       ("cont_llama3_1_fda_e1", "continual/outputPrompts/final_predictions_cont_llama3_1_fda_e1"),
       ("cont_llama3_2_cimafda_e1", "continual/outputPrompts/final_predictions_cont_llama3_2_cimafda_e1")]
rows = []
print(f"{'system':26s} {'decoding':9s} {'F1':>12s} {'F1 noTypeNorm':>13s} {'F1 allOcc':>9s} {'validJSON%':>10s} {'trunc%':>7s} {'labelsOK%':>9s}")
for lab, old in SYS:
    new = [G/f"nopenalty/final_predictions_{lab}_s{s}.jsonl" for s in S]
    if not all(p.exists() for p in new):
        print(f"{lab:26s} clean     (pending)"); continue
    for name, files in [("penalized", [G/f"{old}_s{s}.jsonl" for s in S]), ("clean", new)]:
        m = stats(files); rows.append({"system": lab, "decoding": name, **{k: round(v[0], 2) for k, v in m.items()}, "F1_sd": round(m["F1"][1], 2)})
        print(f"{lab:26s} {name:9s} {m['F1'][0]:6.2f}±{m['F1'][1]:4.2f} {m['F1_notype'][0]:13.2f} {m['F1_all'][0]:9.2f} {m['valid'][0]:10.1f} {m['trunc'][0]:7.1f} {m['lab'][0]:9.1f}", flush=True)
json.dump(rows, open("nopenalty_compare.json", "w"), indent=1)
print("DONE")
