#!/usr/bin/env python3
"""Generate every results table of the CIBM manuscript from the audited result files.

No number in the tables is typed by hand. Sources (Paper_Neurocomputing/audit):
  counts_cache_clean.npz / counts_cache.npz  per-seed, per-document tp/fp/fn (clean / penalized decoding)
  bootstrap_results_clean.csv                hierarchical bootstrap + Holm (families G1, T1, C1, P1, N1)
  per_type_scores_clean.csv                  per-entity-type scores
  Generative/modelsSeeded/{nopenalty,e7}/*_summary.json   JSON validity of the generative runs
Conventions: UNCLEAR kept (official evaluator); per-system values are the mean over the 3 seeds
+- sample SD (ddof = 1); differences and CIs come from the bootstrap file.
"""
import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/gplsi/egrande/Medicamentos")
AUD = ROOT / "Paper_Neurocomputing/audit"
OUT = Path(__file__).resolve().parent
MODELS = ["llama2", "llama3", "llama3_1", "llama3_2"]
MNAME = {"llama2": "Llama 2 7B", "llama3": "Llama 3 8B", "llama3_1": "Llama 3.1 8B", "llama3_2": "Llama 3.2 3B",
         "qwen3_8b": "Qwen3 8B", "salamandra_7b": "Salamandra 7B", "encoder": "RoBERTa-bio-clin-es"}
CNAME = {"cima": "CIMA (es)", "fda": "DailyMed (en)", "cimafda": "CIMA+DailyMed"}

clean = {k.replace("__", "|"): v for k, v in np.load(AUD / "counts_cache_clean.npz").items()}
pen = {k.replace("__", "|"): v for k, v in np.load(AUD / "counts_cache.npz").items()}


def prf(arr):
    """arr [seed, variant, type, k, doc] -> per-seed (P, R, F1) in %, UNCLEAR kept, all types."""
    t = arr[:, 0, 0].sum(-1).astype(float)  # [seed, k]
    tp, fp, fn = t[:, 0], t[:, 1], t[:, 2]
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0) * 100
    r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0) * 100
    f = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0) * 100
    return p, r, f


def ms(x, d=2):
    return f"{np.mean(x):.{d}f} $\\pm$ {np.std(x, ddof=1):.{d}f}"


def f1mean(store, name):
    return float(np.mean(prf(store[name])[2]))


boot = {}
for row in csv.DictReader(open(AUD / "bootstrap_results_clean.csv")):
    boot[(row["system_a"], row["system_b"])] = row


def delta(a, b, bold_sig=True):
    r = boot[(a, b)]
    s = f"{float(r['dF1_mean_of_seeds']):+.2f} [{float(r['CI95_low']):+.2f}, {float(r['CI95_high']):+.2f}]"
    return s + ("$^{*}$" if r["significant"] == "yes" else "")


def json_valid(label_glob):
    vals = [json.load(open(f))["json_parsing_success_rate"] * 100 for f in sorted(glob.glob(label_glob))]
    return f"{np.mean(vals):.1f}" if vals else "--"


NP = ROOT / "Generative/modelsSeeded/nopenalty"
E7 = ROOT / "Generative/modelsSeeded/e7"
GEN_LABEL = {"base_control": "base_{m}", "instruct30": "instr30_{m}", "instruct6": "instr6_{m}"}


def gen_json(m, cfg):
    if m in ("qwen3_8b", "salamandra_7b"):
        return json_valid(str(E7 / f"**/*{m}*summary.json")) if glob.glob(str(E7 / f"**/*{m}*summary.json"), recursive=True) else "--"
    lab = GEN_LABEL.get(cfg, "cont_{m}_" + cfg).format(m=m)
    return json_valid(str(NP / f"final_predictions_{lab}_s*_summary.json"))


def write(name, body):
    body = body.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}").replace(
        "\\end{tabular}", "\\end{tabular}\n\\end{adjustbox}")
    (OUT / name).write_text(body)
    print("wrote", name)


# ---------------------------------------------------------------- Table: main results (no CPT)
rows = []
for m in MODELS + ["qwen3_8b", "salamandra_7b"]:
    for par, cfg, lab in [("tc", "baseline", "Token classification"), ("gen", "base_control", "Generative (base start)")]:
        n = f"{par}|{m}|{cfg}"
        p, r, f = prf(clean[n])
        extra = gen_json(m, cfg) if par == "gen" else "--"
        rows.append(f"{MNAME[m]} & {lab} & {ms(p)} & {ms(r)} & {ms(f)} & {extra} \\\\")
    rows.append("\\addlinespace")
p, r, f = prf(clean["tc|encoder|roberta_bio_clin"])
rows.append(f"{MNAME['encoder']} (encoder) & Token classification & {ms(p)} & {ms(r)} & {ms(f)} & -- \\\\")
write("tab_main.tex", r"""\begin{table}[!htbp]
\centering
\caption{Test-set results without continual pretraining (strict micro-averaged P, R, F1 in \%, mean $\pm$ sample SD over three seeds; clean decoding for all generative systems). Valid JSON: share of the 250 test documents whose output parses as a JSON array. All decoder systems are trained under the same recipe within each paradigm (except a lower generative learning rate for Llama 3).}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccc}
\toprule
Backbone & Paradigm & Precision & Recall & F1 & Valid JSON (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Table: decoding effect
cmp_rows = {}
for line in open(AUD / "nopenalty_compare.txt"):
    parts = line.split()
    if len(parts) == 8 and parts[1] in ("penalized", "clean") and "pending" not in line:
        cmp_rows[(parts[0], parts[1])] = parts
rows = []
for m in MODELS:
    for cfg, lab in [("base_control", "Base start, 30 ep"), ("instruct30", "Instruct start, 30 ep")] + \
                    [(f"{c}_e{e}", f"CPT {CNAME[c]}, ep {e}") for c in ("cima", "fda", "cimafda") for e in (1, 2)]:
        n = f"gen|{m}|{cfg}"
        if n not in pen or n not in clean:
            continue
        a, b = f1mean(pen, n), f1mean(clean, n)
        rows.append((m, lab, a, b))
body = []
for m in MODELS:
    sub = [x for x in rows if x[0] == m]
    pa = np.array([x[2] for x in sub]); cl = np.array([x[3] for x in sub])
    base = [x for x in sub if x[1].startswith("Base")][0]
    body.append(f"{MNAME[m]} & {base[2]:.2f} & {base[3]:.2f} & {base[3]-base[2]:+.2f} & "
                f"{pa[2:].min():.2f}--{pa[2:].max():.2f} & {cl[2:].min():.2f}--{cl[2:].max():.2f} & "
                f"{(cl[2:]-pa[2:]).min():+.2f} to {(cl[2:]-pa[2:]).max():+.2f} \\\\")
diag = []
for lab, nm in [("base_llama3_2", "Llama 3.2 base start"), ("cont_llama3_fda_e1", "Llama 3 CPT DailyMed ep 1"),
                ("cont_llama3_1_fda_e1", "Llama 3.1 CPT DailyMed ep 1"), ("cont_llama3_2_cimafda_e1", "Llama 3.2 CPT CIMA+DailyMed ep 1")]:
    pz, cz = cmp_rows[(lab, "penalized")], cmp_rows[(lab, "clean")]
    # columns: system decoding F1 F1noTypeNorm F1allOcc validJSON trunc labelsOK
    diag.append(f"{nm} & {pz[-3]} $\\rightarrow$ {cz[-3]} & {pz[-2]} $\\rightarrow$ {cz[-2]} & {pz[-1]} $\\rightarrow$ {cz[-1]} & {cz[-4]} \\\\")
write("tab_decoding.tex", r"""\begin{table}[!htbp]
\centering
\caption{Effect of the anti-repetition decoding settings on generative extraction (F1 in \%, mean over three seeds). \emph{Penalized}: the per-family settings used in our earlier runs (repetition penalty 1.01--1.96, no-repeat n-gram size 6, and a penalized retry on invalid JSON). \emph{Clean}: identical adapters and beam settings with these three components removed. CPT columns give the range over the six continually pretrained checkpoints of each family.}
\label{tab:decoding}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Base start (no CPT)} & \multicolumn{3}{c}{CPT checkpoints (6 per family)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Backbone & Penalized & Clean & $\Delta$ & Penalized & Clean & $\Delta$ \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\vspace{2mm}
\begin{tabular}{lcccc}
\toprule
System (penalized $\rightarrow$ clean) & Valid JSON (\%) & Truncated (\%) & Labels spelled correctly (\%) & F1, all-occurrence alignment \\
\midrule
""" + "\n".join(diag) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Table: continual pretraining effects
body = []
for m in MODELS:
    first = True
    for c in ("cima", "fda", "cimafda"):
        for e in (1, 2):
            cfg = f"{c}_e{e}"
            tcn, gn = f"tc|{m}|{cfg}", f"gen|{m}|{cfg}"
            mm = f"\\multirow{{6}}{{*}}{{{MNAME[m]}}}" if first else ""
            first = False
            body.append(f"{mm} & {CNAME[c]} & {e} & {f1mean(clean, tcn):.2f} & {delta(tcn, f'tc|{m}|baseline')} & "
                        f"{f1mean(clean, gn):.2f} & {delta(gn, f'gen|{m}|base_control')} \\\\")
    body.append(f" & \\textit{{no CPT}} & -- & {f1mean(clean, f'tc|{m}|baseline'):.2f} & -- & "
                f"{f1mean(clean, f'gen|{m}|base_control'):.2f} & -- \\\\")
    body.append("\\midrule" if m != MODELS[-1] else "")
write("tab_cpt.tex", r"""\begin{table}[!htbp]
\centering
\caption{Continual pretraining (CPT) versus the matched no-CPT baseline trained with the same recipe from the same base checkpoint. F1 in \% (mean of three seeds; clean decoding for generation). $\Delta$F1 with 95\% hierarchical bootstrap CI (documents $\times$ seeds, $B=10{,}000$); $^{*}$ significant after Holm correction within each paradigm (24 comparisons each).}
\label{tab:cpt}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccccc}
\toprule
 & & & \multicolumn{2}{c}{Token classification} & \multicolumn{2}{c}{Generative extraction} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Backbone & CPT corpus & Ep. & F1 & $\Delta$F1 [95\% CI] & F1 & $\Delta$F1 [95\% CI] \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Table: controls + paradigm gap + new backbones
ctrl = []
for m in MODELS:
    ctrl.append(f"{MNAME[m]} & Instruct start vs.\\ base start (both 30 ep) & {delta(f'gen|{m}|instruct30', f'gen|{m}|base_control')} \\\\")
for m in MODELS:
    ctrl.append(f"{MNAME[m]} & Instruct 6 ep vs.\\ instruct 30 ep & {delta(f'gen|{m}|instruct6', f'gen|{m}|instruct30')} \\\\")
gap = []
for (a, b), r in boot.items():
    if r["family"].startswith("P1") or r["family"].startswith("N1"):
        def nm(s):
            par, m, cfg = s.split("|")
            par = "TC" if par == "tc" else "Gen"
            cfg = {"baseline": "", "base_control": "", "roberta_bio_clin": ""}.get(cfg, " " + cfg.replace("_e", " ep ").replace("cimafda", "CIMA+DailyMed").replace("cima", "CIMA").replace("fda", "DailyMed"))
            return f"{par} {MNAME[m]}{cfg}"
        gap.append(f"{nm(a)} vs.\\ {nm(b)} & {float(r['F1_a']):.2f} & {float(r['F1_b']):.2f} & {delta(a, b)} \\\\")
write("tab_controls.tex", r"""\begin{table}[!htbp]
\centering
\caption{Control comparisons for generative extraction (clean decoding). $\Delta$F1 in percentage points with 95\% hierarchical bootstrap CI; $^{*}$ significant after Holm correction within the family.}
\label{tab:controls}
\footnotesize
\begin{tabular}{llc}
\toprule
Backbone & Comparison & $\Delta$F1 [95\% CI] \\
\midrule
""" + "\n".join(ctrl) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
write("tab_gap.tex", r"""\begin{table}[!htbp]
\centering
\caption{Paradigm and backbone comparisons (F1 in \%, mean of three seeds; clean decoding). For the Llama families each paradigm is represented by its best continually pretrained configuration; the corresponding no-CPT gaps are in Table~\ref{tab:main}. $\Delta$F1 with 95\% hierarchical bootstrap CI; $^{*}$ significant after Holm correction within the family.}
\label{tab:gap}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccc}
\toprule
Comparison (A vs.\ B) & F1 A & F1 B & $\Delta$F1 [95\% CI] \\
\midrule
""" + "\n".join(gap) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Table: per entity type
pt = {}
for r in csv.DictReader(open(AUD / "per_type_scores_clean.csv")):
    pt[(r["system"], r["type"])] = r
TYPES = ["NORMALIZABLES", "PROTEINAS", "UNCLEAR", "NO_NORMALIZABLES"]
sel = [("tc|encoder|roberta_bio_clin", "Encoder RoBERTa-bio-clin-es (TC)"), ("tc|salamandra_7b|baseline", "Salamandra 7B (TC)"),
       ("tc|qwen3_8b|baseline", "Qwen3 8B (TC)"), ("tc|llama3_1|baseline", "Llama 3.1 8B (TC)"),
       ("gen|llama3_1|base_control", "Llama 3.1 8B (Gen)"), ("gen|qwen3_8b|base_control", "Qwen3 8B (Gen)"),
       ("gen|llama3_2|base_control", "Llama 3.2 3B (Gen)")]
body = [f"{lab} & " + " & ".join(f"{float(pt[(s, t)]['F1']):.1f}" for t in TYPES) + " \\\\" for s, lab in sel]
gold = " & ".join(pt[(sel[0][0], t)]["gold_count"] for t in TYPES)
write("tab_types.tex", r"""\begin{table}[!htbp]
\centering
\caption{Per-entity-type F1 (\%) on the test set, seed-pooled (clean decoding for generative systems).}
\label{tab:types}
\footnotesize
\begin{tabular}{lcccc}
\toprule
System & NORMALIZABLES & PROTEINAS & UNCLEAR & NO\_NORMALIZABLES \\
\midrule
""" + "\n".join(body) + r"""
\midrule
Gold test entities & """ + gold + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- key numbers for the text (checked by hand against prose)
keys = {}
for n in clean:
    keys[n] = round(f1mean(clean, n), 2)
json.dump(keys, open(OUT / "f1_clean_means.json", "w"), indent=1, sort_keys=True)
print("wrote f1_clean_means.json")

# ---------------------------------------------------------------- Table: continual pretraining budget
tok = json.load(open(AUD / "corpus_tokens.json"))
rows = []
for key, v in tok.items():
    corpus, vocab = [x.strip() for x in key.split("|")]
    corpus = corpus.replace("DailyMed/FDA", "DailyMed")
    rows.append(f"{corpus} & {vocab} & {v['docs']:,} & {v['words']/1e6:.1f}M & {v['tokens']/1e6:.1f}M & {v['optimizer_steps_per_epoch']:,} \\\\")
write("tab_cpt_budget.tex", r"""\begin{table}[!htbp]
\centering
\caption{Continual pretraining corpora and budget per epoch (2,048-token windows with 512-token overlap; 12 windows per optimizer step). The combined CIMA+DailyMed corpus is the union of both.}
\label{tab:cpt_budget}
\footnotesize
\begin{tabular}{llcccc}
\toprule
Corpus & Tokenizer & Documents & Words & Tokens & Optimizer steps / epoch \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
