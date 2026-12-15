#!/usr/bin/env python3
"""Generate every results table of the CIBM manuscript from the audited result files.

No number in the tables is typed by hand. Sources (Paper_Neurocomputing/audit):
  counts_cache_clean.npz / counts_cache.npz  per-seed, per-document tp/fp/fn (clean / penalized decoding)
  bootstrap_results_clean.csv                hierarchical bootstrap + Holm (families G1, T1, C1, P1, N1)
  per_type_scores_clean.csv                  per-entity-type scores
  Generative/modelsSeeded/{nopenalty,e7}/*_summary.json   JSON validity of the generative runs
Conventions: primary scoring = official PharmaCoNER 3-class (UNCLEAR excluded; variant index 1 in the caches).
Table 2 is descriptive (mean over seeds +- sample SD, ddof = 1). All other F1 values are seed-pooled micro-F1
(TP/FP/FN summed over the 3 seeds), the quantity tested by the bootstrap; differences/CIs/p from the bootstrap file.
"""
import csv
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path("/home/gplsi/egrande/Medicamentos")
AUD = ROOT / "Paper_Neurocomputing/audit"
OUT = Path(__file__).resolve().parent
MODELS = ["llama2", "llama3", "llama3_1", "llama3_2"]
CFGS_ALL = ["base_control"] + [f"{c}_{e}" for c in ("cima", "fda", "cimafda") for e in ("e1", "e2")]
MNAME = {"llama2": "Llama 2 7B", "llama3": "Llama 3 8B", "llama3_1": "Llama 3.1 8B", "llama3_2": "Llama 3.2 3B",
         "qwen3_8b": "Qwen3 8B", "salamandra_7b": "Salamandra 7B", "encoder": "RoBERTa-bio-clin-es"}
CNAME = {"cima": "CIMA (es)", "fda": "DailyMed (en)", "cimafda": "CIMA+DailyMed"}

clean = {k.replace("__", "|"): v for k, v in np.load(AUD / "counts_cache_clean.npz").items()}
pen = {k.replace("__", "|"): v for k, v in np.load(AUD / "counts_cache.npz").items()}


V = 1  # 0 = 4-class (UNCLEAR kept), 1 = official 3-class


def prf(arr, v=None):
    """arr [seed, variant, type, k, doc] -> per-seed (P, R, F1) in %, all types."""
    t = arr[:, V if v is None else v, 0].sum(-1).astype(float)  # [seed, k]
    tp, fp, fn = t[:, 0], t[:, 1], t[:, 2]
    p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0) * 100
    r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0) * 100
    f = np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0) * 100
    return p, r, f


def ms(x, d=2):
    return f"{np.mean(x):.{d}f} $\\pm$ {np.std(x, ddof=1):.{d}f}"


def f1mean(store, name, v=None):
    """Seed-pooled micro-F1 (%)."""
    t = store[name][:, V if v is None else v, 0].sum((0, -1)).astype(float)
    return float(2 * t[0] / max(2 * t[0] + t[1] + t[2], 1) * 100)


boot = {}
for row in csv.DictReader(open(AUD / "bootstrap_results_clean_noUNCLEAR.csv")):
    boot[(row["system_a"], row["system_b"])] = row
boot_cg = {}  # token classifiers rescored on the document-level (common) gold
for row in csv.DictReader(open(AUD / "bootstrap_results_clean_noUNCLEAR_commongold.csv")):
    boot_cg[(row["system_a"], row["system_b"])] = row
dec = {r["system"]: r for r in csv.DictReader(open(AUD / "decoding_bootstrap.csv"))}


def delta(a, b, src=None):
    r = (src or boot)[(a, b)]
    s = f"{float(r['dF1_pooled']):+.2f} [{float(r['CI95_low']):+.2f}, {float(r['CI95_high']):+.2f}]"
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
    for par, cfg, lab in [("tc", "baseline", "Token classification"), ("gen", "base_control", "Generative")]:
        n = f"{par}|{m}|{cfg}"
        p, r, f = prf(clean[n])
        extra = gen_json(m, cfg) if par == "gen" else "--"
        name = f"\\multirow{{2}}{{*}}{{{MNAME[m]}}}" if par == "tc" else ""
        rows.append(f"{name} & {lab} & {ms(p)} & {ms(r)} & {ms(f)} & {extra} \\\\")
    rows.append("\\addlinespace")
p, r, f = prf(clean["tc|encoder|roberta_bio_clin"])
rows.append(f"{MNAME['encoder']} & Token classification & {ms(p)} & {ms(r)} & {ms(f)} & -- \\\\")
write("tab_main.tex", r"""\begin{table}[!htbp]
\centering
\caption{Test-set results without continual pretraining (official three-class strict micro-averaged P, R, F1 in \%, mean $\pm$ sample SD over three seeds; clean decoding for all generative systems). Generative systems start from the base checkpoint. Valid JSON: share of the 750 document-seed outputs (250 test documents $\times$ 3 seeds) that parse as a JSON array. RoBERTa-bio-clin-es is the encoder reference. All decoder systems are trained under the same recipe within each paradigm (except a lower generative learning rate for Llama 3).}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llcccc}
\toprule
Backbone & Paradigm & Precision & Recall & F1 & Valid JSON (\%) \\
 & & \multicolumn{3}{c}{mean $\pm$ SD over three seeds} & \\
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
    base = dec[f"gen|{m}|base_control"]
    cpt = [dec[f"gen|{m}|{c}_{e}"] for c in ("cima", "fda", "cimafda") for e in ("e1", "e2")]
    cl = [float(r["F1_clean"]) for r in cpt]; pa = [float(r["F1_penalized"]) for r in cpt]; dd = [float(r["dF1_pooled"]) for r in cpt]
    nsig = sum(r["significant"] == "yes" for r in cpt)
    star = "$^{*}$" if base["significant"] == "yes" else ""
    body.append(f"{MNAME[m]} & {float(base['F1_penalized']):.2f} & {float(base['F1_clean']):.2f} & "
                f"{float(base['dF1_pooled']):+.2f} [{float(base['CI95_low']):+.2f}, {float(base['CI95_high']):+.2f}]{star} & "
                f"{min(pa):.2f}--{max(pa):.2f} & {min(cl):.2f}--{max(cl):.2f} & {min(dd):+.2f} to {max(dd):+.2f} ({nsig}/6) \\\\")
diag = []
for lab, nm in [("base_llama3_2", "Llama 3.2 base start"), ("cont_llama3_fda_e1", "Llama 3 CPT DailyMed ep 1"),
                ("cont_llama3_1_fda_e1", "Llama 3.1 CPT DailyMed ep 1"), ("cont_llama3_2_cimafda_e1", "Llama 3.2 CPT CIMA+DailyMed ep 1")]:
    pz, cz = cmp_rows[(lab, "penalized")], cmp_rows[(lab, "clean")]
    # columns: system decoding F1 F1noTypeNorm F1allOcc validJSON trunc labelsOK
    diag.append(f"{nm} & {pz[-3]} $\\rightarrow$ {cz[-3]} & {pz[-2]} $\\rightarrow$ {cz[-2]} & {pz[-1]} $\\rightarrow$ {cz[-1]} \\\\")
write("tab_decoding.tex", r"""\begin{table}[!htbp]
\centering
\caption{Effect of the anti-repetition decoding settings on generative extraction (official three-class F1 in \%, seed-pooled). \emph{Penalized}: the per-backbone settings of the preliminary configuration (repetition penalty 1.01--1.96, no-repeat n-gram size 6, and a penalized retry on invalid JSON). \emph{Clean}: identical adapters and beam settings with these three components removed. $\Delta$ = clean $-$ penalized with unadjusted 95\% paired bootstrap CI; $^{*}$ Holm-adjusted $p<0.05$ in the family of 28 comparisons (base start and six CPT checkpoints per backbone); documents and adapters are resampled jointly for both arms. A CI that excludes zero does not by itself imply Holm-adjusted significance. CPT columns give the range over the six continually pretrained checkpoints of each backbone and, in brackets, how many differences are Holm-significant. Lower part: percentages of the 750 document-seed outputs (labels: of all generated entities).}
\label{tab:decoding}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Base start (no CPT)} & \multicolumn{3}{c}{CPT checkpoints (6 per backbone)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Backbone & Penalized & Clean & $\Delta$ [95\% CI] & Penalized & Clean & $\Delta$ (significant) \\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}

\vspace{2mm}
\begin{tabular}{lccc}
\toprule
System (penalized $\rightarrow$ clean) & Valid JSON (\% of outputs) & Truncated (\% of outputs) & Labels spelled correctly (\%) \\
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
\caption{Continual pretraining (CPT) versus the matched no-CPT baseline trained with the same recipe from the same base checkpoint. Official three-class F1 in \%, seed-pooled; clean decoding for generation. $\Delta$F1 with unadjusted 95\% bootstrap CI (documents and fine-tuned models resampled as crossed factors, $B=10{,}000$); $^{*}$ Holm-adjusted $p<0.05$ within each paradigm (24 comparisons each). Differences are computed from unrounded values; a CI that excludes zero does not by itself imply Holm-adjusted significance.}
\label{tab:cpt}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccccc}
\toprule
 & & & \multicolumn{2}{c}{Token classification} & \multicolumn{2}{c}{Generative extraction} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Backbone & CPT corpus & Ep. & F1 (pooled) & $\Delta$F1 [95\% CI] & F1 (pooled) & $\Delta$F1 [95\% CI] \\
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
FAMS = [("P1", "\\textit{Token-classification vs.\\ generative pipeline, no CPT (6 comparisons)}"),
        ("N1", "\\textit{Backbones vs.\\ the Llama 3.1 8B reference fixed before testing and the encoder (5 comparisons)}")]
for fam_id, head in FAMS:
    gap.append(f"\\multicolumn{{4}}{{l}}{{{head}}} \\\\")
    for (a, b), r in boot_cg.items():
        if r["family"].startswith(fam_id):
            def nm(s):
                par, m, cfg = s.split("|")
                return f"{'TC' if par == 'tc' else 'Gen'} {MNAME[m]}"
            if (a, b) == ("gen|qwen3_8b|base_control", "gen|llama3_1|base_control"):
                u = {x["model"]: x for x in csv.DictReader(open(AUD / "uniform_compare.csv"))}["qwen3_vs_llama3_1"]
                st_ = "$^{*}$" if u["significant"] == "yes" else ""
                gap.append(f"Gen Qwen3 8B vs.\\ Gen Llama 3.1 8B$^{{\\dagger}}$ & {float(u['F1_uniform']):.2f} & {float(u['F1_reference']):.2f} & "
                           f"{float(u['dF1_pooled']):+.2f} [{float(u['CI95_low']):+.2f}, {float(u['CI95_high']):+.2f}]{st_} \\\\")
                continue
            gap.append(f"{nm(a)} vs.\\ {nm(b)} & {float(r['F1_a_pooled']):.2f} & {float(r['F1_b_pooled']):.2f} & {delta(a, b, boot_cg)} \\\\")
write("tab_controls.tex", r"""\begin{table}[!htbp]
\centering
\caption{Control comparisons for generative extraction (clean decoding, official three-class scoring). $\Delta$F1 (seed-pooled) in percentage points with unadjusted 95\% bootstrap CI; $^{*}$ Holm-adjusted $p<0.05$ within the family of 8 comparisons; a CI that excludes zero does not by itself imply Holm-adjusted significance.}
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
\caption{Comparisons specified before testing between pipelines and between backbones, all without continual pretraining (three-class F1 in \%, seed-pooled; clean decoding). All systems are scored on the document-level gold: the 42 entities missing from the token classifiers' sentence-level gold count as their false negatives. Sentence-level values are in Tables~\ref{tab:main} and~\ref{tab:scoring} and give the same significance decisions. $\Delta$F1 with unadjusted 95\% bootstrap CI; $^{*}$ Holm-adjusted $p<0.05$ within each family. $^{\dagger}$Both systems decoded with the same fixed, untuned clean configuration (Section~\ref{subsec:res_decoding}); tested in the decoding-robustness family. Differences are computed from unrounded values; a CI that excludes zero does not by itself imply Holm-adjusted significance.}
\label{tab:gap}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccc}
\toprule
Comparison (A vs.\ B) & F1 A (pooled) & F1 B (pooled) & $\Delta$F1 [95\% CI] \\
\midrule
""" + "\n".join(gap) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Table: per entity type
TIDX = {"NORMALIZABLES": 1, "NO_NORMALIZABLES": 2, "PROTEINAS": 3, "UNCLEAR": 4}  # type axis of the caches
TYPES = ["NORMALIZABLES", "PROTEINAS", "NO_NORMALIZABLES", "UNCLEAR"]


def type_f1(name, t):
    x = clean[name][:, 0, TIDX[t]].sum((0, -1)).astype(float)  # pooled over seeds and documents
    return 2 * x[0] / max(2 * x[0] + x[1] + x[2], 1) * 100


def gold(name, t):
    x = clean[name][0, 0, TIDX[t]].sum(-1)
    return int(x[0] + x[2])


sel = [("tc|encoder|roberta_bio_clin", "Encoder RoBERTa-bio-clin-es (TC)"), ("tc|salamandra_7b|baseline", "Salamandra 7B (TC)"),
       ("tc|qwen3_8b|baseline", "Qwen3 8B (TC)"), ("tc|llama3_1|baseline", "Llama 3.1 8B (TC)"),
       ("gen|llama3_1|base_control", "Llama 3.1 8B (Gen)"), ("gen|qwen3_8b|base_control", "Qwen3 8B (Gen)"),
       ("gen|llama3_2|base_control", "Llama 3.2 3B (Gen)")]
body = [f"{lab} & " + " & ".join(f"{type_f1(s, t):.1f}" for t in TYPES) + " \\\\" for s, lab in sel]
g_gen = " & ".join(str(gold("gen|llama3_1|base_control", t)) for t in TYPES)
g_tc = " & ".join(str(gold("tc|llama3_1|baseline", t)) for t in TYPES)
write("tab_types.tex", r"""\begin{table}[!htbp]
\centering
\caption{Per-entity-type F1 (\%) on the test set, seed-pooled (clean decoding for generative systems). UNCLEAR is not part of the official scoring and is shown for completeness. The token-classification gold lacks 42 entities lost in the sentence-level conversion (Section~\ref{subsec:data}).}
\label{tab:types}
\footnotesize
\begin{tabular}{lcccc}
\toprule
System & NORMALIZABLES & PROTEINAS & NO\_NORMALIZABLES & UNCLEAR \\
\midrule
""" + "\n".join(body) + r"""
\midrule
Gold entities, document level (generative) & """ + g_gen + r""" \\
Gold entities, sentence level (token classification) & """ + g_tc + r""" \\
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix: 4-class scoring + TC gold sensitivity
CG4 = {}  # seed-pooled 4-class F1 on the common document-level gold (bootstrap_stats.py --decoding clean --common_gold)
for r in csv.DictReader(open(AUD / "bootstrap_results_clean_commongold.csv")):
    CG4[r["system_a"]], CG4[r["system_b"]] = float(r["F1_a_pooled"]), float(r["F1_b_pooled"])
MISSING = sum(gold("gen|llama3_1|base_control", t) - gold("tc|llama3_1|baseline", t) for t in TYPES)
rows = []
for n, lab in [("tc|llama2|baseline", "Llama 2 7B (TC)"), ("tc|llama3|baseline", "Llama 3 8B (TC)"),
               ("tc|llama3_1|baseline", "Llama 3.1 8B (TC)"), ("tc|llama3_2|baseline", "Llama 3.2 3B (TC)"),
               ("tc|qwen3_8b|baseline", "Qwen3 8B (TC)"), ("tc|salamandra_7b|baseline", "Salamandra 7B (TC)"),
               ("tc|encoder|roberta_bio_clin", "RoBERTa-bio-clin-es (TC)"),
               ("gen|llama3|base_control", "Llama 3 8B (Gen)"), ("gen|llama3_1|base_control", "Llama 3.1 8B (Gen)"),
               ("gen|llama3_2|base_control", "Llama 3.2 3B (Gen)"), ("gen|qwen3_8b|base_control", "Qwen3 8B (Gen)")]:
    f3, f4 = f1mean(clean, n, 1), CG4[n]
    if n.startswith("tc"):
        t = clean[n][:, 1, 0].sum((0, -1)).astype(float)
        fn = t[2] + 3 * (MISSING - 0)  # the 42 lost entities (none is UNCLEAR) counted as misses in each of 3 seeds
        sens = f"{2 * t[0] / (2 * t[0] + t[1] + fn) * 100:.2f}"
    else:
        sens = "--"
    rows.append(f"{lab} & {f3:.2f} & {sens} & {f4:.2f} \\\\")
write("tab_scoring.tex", r"""\begin{table}[!htbp]
\centering
\caption{Sensitivity of the main results to the scoring definition (seed-pooled F1, \%, no continual pretraining, clean decoding). Three-class scoring is the official PharmaCoNER definition used throughout the paper. \emph{Sentence-level gold}: the gold used to train and score the token classifiers. \emph{Document-level gold}: the official test annotations, also used for the generative systems; token classifiers are rescored with the """ + str(MISSING) + r""" entities missing from their sentence-level gold counted as false negatives, i.e.\ against the same entity set as the generative systems. \emph{Document-level gold (4-class)}: UNCLEAR also scored, all systems on the same document-level gold (the entities missing from the token classifiers' sentence-level gold counted as their false negatives). All bootstrap tests were recomputed with 4-class scoring on this common gold; the changed significance decisions are reported in Section~\ref{subsec:stats}.}
\label{tab:scoring}
\footnotesize
\begin{tabular}{lccc}
\toprule
System & \makecell{Sentence-level gold\\(3-class)} & \makecell{Document-level gold\\(3-class)} & \makecell{Document-level gold\\(4-class)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix: generative diagnostics
dg = json.load(open(AUD / "generative_diagnostics.json"))
LAB = {"base_llama3": "Llama 3 8B, base start", "base_llama3_1": "Llama 3.1 8B, base start", "base_llama3_2": "Llama 3.2 3B, base start",
       "cont_llama3_fda_e1": "Llama 3 8B, CPT DailyMed ep 1", "cont_llama3_1_fda_e1": "Llama 3.1 8B, CPT DailyMed ep 1",
       "cont_llama3_2_cimafda_e1": "Llama 3.2 3B, CPT CIMA+DailyMed ep 1"}
rows = []
for k, lab in LAB.items():
    for dmode in ("penalized", "clean"):
        d = dg["decomposition"][f"{k}|{dmode}"]
        fails = 100 - d["valid_json"]
        trunc_share = f"{100 * d['truncated'] / fails:.0f}" if fails > 0 else "--"
        rows.append(f"{lab if dmode == 'penalized' else ''} & {dmode} & {d['F1_raw']:.2f} & {d['F1_+offset']:.2f} & {d['F1_+type+offset']:.2f} & "
                    f"{d['F1_offset=all']:.2f} & {d['F1_offset=seq']:.2f} & {d['valid_json']:.1f} & {trunc_share} & {d['median_gold_failed']:.0f} / {d['median_gold_ok']:.0f} \\\\")
    rows.append("\\addlinespace")
jr = [f"{MNAME[m]}, CPT {CNAME[c.split('_e')[0]]} ep {c[-1]} & {v['valid_base']:.1f} & {v['valid_cpt']:.1f} & {v['joint_docs']} & "
      f"{v['F1_base_joint']:.2f} & {v['F1_cpt_joint']:.2f} & {v['delta_joint']:+.2f} \\\\"
      for mc, v in dg["penalized_cpt_vs_base"].items() for m, c in [mc.split("|")]]
write("tab_diagnostics.tex", r"""\begin{table}[!htbp]
\centering
\caption{Diagnostics of generative outputs (official three-class F1 in \%, seed-pooled). \emph{Generated offsets}: entities scored with the offsets and labels written by the model. \emph{Alignment only}: offsets replaced by the first occurrence of the mention string, labels as generated. \emph{Scored pipeline}: alignment plus label normalization (the configuration used throughout the paper). \emph{All occurrences}: every occurrence of the mention string annotated. \emph{Sequential}: the $n$-th generated mention of a string aligned to its $n$-th occurrence (Section~\ref{subsec:res_align}). Truncated: share of the document-seed outputs without valid JSON whose output has no closing bracket. Gold entities: median number of gold entities in documents without / with valid JSON.}
\label{tab:diagnostics}
\footnotesize
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llcccccccc}
\toprule
System & Decoding & \makecell{Generated\\offsets} & \makecell{Alignment\\only} & \makecell{Scored\\pipeline} & \makecell{All\\occurrences} & \makecell{Sequential} & \makecell{Valid\\JSON (\%)} & \makecell{Truncated\\(\% of failures)} & \makecell{Gold entities\\failed / valid} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}

\vspace{2mm}
\begin{tabular}{lcccccc}
\toprule
Penalized decoding & \makecell{Valid JSON,\\base start (\%)} & \makecell{Valid JSON,\\CPT (\%)} & \makecell{Document-seed pairs\\valid in both (of 750)} & \makecell{F1 base start,\\joint documents} & \makecell{F1 CPT,\\joint documents} & $\Delta$ \\
\midrule
""" + "\n".join(jr) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix: all decoding contrasts
rows = []
for m in MODELS:
    for c in CFGS_ALL:
        r = dec[f"gen|{m}|{c}"]
        lab = "base start" if c == "base_control" else f"CPT {CNAME[c.split('_e')[0]]} ep {c[-1]}"
        star = "$^{*}$" if r["significant"] == "yes" else ""
        rows.append(f"{MNAME[m] if c == 'base_control' else ''} & {lab} & {float(r['F1_penalized']):.2f} & {float(r['F1_clean']):.2f} & "
                    f"{float(r['dF1_pooled']):+.2f} [{float(r['CI95_low']):+.2f}, {float(r['CI95_high']):+.2f}]{star} \\\\")
    rows.append("\\addlinespace")
write("tab_decoding_all.tex", r"""\begin{table}[!htbp]
\centering
\caption{All 28 decoding contrasts (clean $-$ penalized, same adapters; official three-class F1 in \%, seed-pooled). Unadjusted 95\% paired bootstrap CIs (documents and adapters resampled jointly for both arms); $^{*}$ Holm-adjusted $p<0.05$ in the family of 28.}
\label{tab:decoding_all}
\footnotesize
\begin{tabular}{llccc}
\toprule
Backbone & Checkpoint & Penalized & Clean & $\Delta$F1 [95\% CI] \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- key numbers for the text (checked by hand against prose)
keys = {"MISSING_TC_GOLD": MISSING}
for n in clean:
    keys[n] = round(f1mean(clean, n), 2)
for n in pen:
    keys["PEN " + n] = round(f1mean(pen, n), 2)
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

# ---------------------------------------------------------------- Table: E9 replication on CardioCCC (analysis plan fixed before training)
sc = json.load(open(AUD / "e9_scores.json"))
dg9 = json.load(open(AUD / "e9_diag.json"))
bt = {(r["system_a"], r["system_b"]): r for r in csv.DictReader(open(AUD / "e9_bootstrap.csv"))}
def d9(a, b):
    r = bt[(a, b)]
    st_ = "$^{*}$" if r["significant"] == "yes" else ""
    return f"{float(r['dF1_pooled']):+.2f} [{float(r['CI95_low']):+.2f}, {float(r['CI95_high']):+.2f}]{st_}"
rows = []
for m in ("llama3_1", "llama3_2"):
    for k, lab in ((f"gen|{m}|penalized", "Generative, penalized decoding"), (f"gen|{m}|clean", "Generative, clean decoding"), (f"tc|{m}", "Token classification")):
        s9 = sc[k]
        extra = f"{dg9[k]['valid_json']:.1f} & {dg9[k]['labels_ok']:.1f}" if k in dg9 else "-- & --"
        name = f"\\multirow{{3}}{{*}}{{{MNAME[m]}}}" if k.endswith("penalized") else ""
        rows.append(f"{name} & {lab} & {s9['P']:.2f} & {s9['R']:.2f} & {s9['F1']:.2f} & {extra} \\\\")
    rows.append("\\addlinespace")
s9 = sc["tc|encoder"]
rows.append(f"{MNAME['encoder']} & Token classification & {s9['P']:.2f} & {s9['R']:.2f} & {s9['F1']:.2f} & -- & -- \\\\")
tests = []
for m in ("llama3_1", "llama3_2"):
    tests.append(f"{MNAME[m]} & {d9(f'gen|{m}|clean', f'gen|{m}|penalized')} & {d9(f'tc|{m}', f'gen|{m}|clean')} & {d9('tc|encoder', f'tc|{m}')} \\\\")
write("tab_e9.tex", r"""\begin{table}[!htbp]
\centering
\caption{Replication on CardioCCC-es (MultiCardioNER drug track; 250 test documents, 1,717 FARMACO mentions). All systems are trained on DrugTEMIST-es and scored on the same document-level gold (strict P, R, F1 in \%, seed-pooled over three seeds). Valid JSON: share of generated chunks whose output parses; Labels OK: share of generated labels spelled exactly \texttt{FARMACO}. Lower part: tests fixed in the analysis plan, $\Delta$F1 with unadjusted 95\% bootstrap CI (paired adapters for decoding); $^{*}$ Holm-adjusted $p<0.05$ within each family of two comparisons.}
\label{tab:e9}
\footnotesize
\begin{tabular}{llccccc}
\toprule
Backbone & System & Precision & Recall & F1 & Valid JSON (\%) & Labels OK (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\vspace{2mm}
\begin{tabular}{lccc}
\toprule
Backbone & \makecell{Decoding\\(clean $-$ penalized)} & \makecell{Pipelines\\(TC $-$ generative, clean)} & \makecell{Encoder\\($-$ TC of the backbone)} \\
\midrule
""" + "\n".join(tests) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Appendix: every hypothesis test with its family
def fam_rows(path, fam_map, timing):
    out = []
    for r in csv.DictReader(open(path)):
        f = fam_map(r)
        if f is None:
            continue
        out.append((f, r, timing))
    return out
def short(n):
    par, m, cfg = (n.split("|") + ["", ""])[:3]
    name = MNAME.get(m, m)
    return f"{'TC' if par == 'tc' else 'Gen'} {name}{'' if cfg in ('', 'baseline', 'base_control', 'roberta_bio_clin') else ' ' + cfg.replace('_', ' ')}"
H = []
for r in csv.DictReader(open(AUD / "decoding_bootstrap.csv")):
    H.append(("D1 decoding, PharmaCoNER (28)", f"{short(r['system'])} clean vs penalized", r["dF1_pooled"], r["p_boot"], r["p_holm"], "fixed before testing; settings retrospective"))
for r in csv.DictReader(open(AUD / "uniform_compare.csv")):
    lab = "Gen Qwen3 8B vs Gen Llama 3.1 8B (fixed decoding)" if r["model"].startswith("qwen") else f"Gen {MNAME[r['model']]} fixed vs {r['reference'].replace('_', ' ')}"
    H.append(("D1b untuned decoding (9)", lab, r["dF1_pooled"], r["p_boot"], r["p_holm"], "fixed before testing"))
for r in csv.DictReader(open(AUD / "bootstrap_results_clean_noUNCLEAR.csv")):
    fm = r["family"].split(":")[0]
    if fm in ("G1", "T1", "C1"):
        name = {"G1": "CPT generative (24)", "T1": "CPT token classification (24)", "C1": "training controls (8)"}[fm]
        H.append((name, f"{short(r['system_a'])} vs {short(r['system_b'])}", r["dF1_pooled"], r["p_boot"], r["p_holm"], "fixed before testing"))
for r in csv.DictReader(open(AUD / "bootstrap_results_clean_noUNCLEAR_commongold.csv")):
    fm = r["family"].split(":")[0]
    if fm in ("P1", "N1"):
        name = {"P1": "pipelines, PharmaCoNER (6)", "N1": "backbones and encoder (5)"}[fm]
        H.append((name, f"{short(r['system_a'])} vs {short(r['system_b'])}", r["dF1_pooled"], r["p_boot"], r["p_holm"], "fixed before testing"))
for par in ("tc", "gen"):
    for r in csv.DictReader(open(AUD / f"e10_envcheck_{par}.csv")):
        name = {"ENV-T": "ENV-T environment, TC Llama 3.2 (6)", "CPT-T": "CPT-T matched, TC Llama 3.2 (6)",
                "ENV-G": "ENV-G environment, Gen Llama 3.2 (6)", "CPT-G": "CPT-G matched, Gen Llama 3.2 (6)"}[r["family"]]
        nice = lambda t: re.sub(r"(cimafda|cima|fda)_e(\d)", lambda m: {"cima": "CIMA", "fda": "DailyMed", "cimafda": "CIMA+DailyMed"}[m.group(1)] + " ep " + m.group(2), t)
        H.append((name, f"{nice(r['A'])} vs {nice(r['B'])}", r["dF1"], r["p_boot"], r["p_holm"], "planned before the reruns"))
for r in csv.DictReader(open(AUD / "e9_bootstrap.csv")):
    name = {"D2": "D2 decoding, CardioCCC (2)", "P2": "P2 pipelines, CardioCCC (2)", "N2": "N2 encoder, CardioCCC (2)"}[r["family"].split(":")[0]]
    H.append((name, f"{short(r['system_a'])} vs {short(r['system_b'])}", r["dF1_pooled"], r["p_boot"], r["p_holm"], "planned before training"))
for f_, nm in (("seq_alignment.csv", None), ("e9_seq.csv", None)):
    for r in csv.DictReader(open(AUD / f_)):
        fm = r["family"].split(":")[0]
        name = {"A1": "A1 sequential vs first-occurrence alignment, PharmaCoNER (6)", "P1-seq": "P1-seq pipelines, sequential alignment, PharmaCoNER (6)",
                "A2": "A2 sequential vs first-occurrence alignment, CardioCCC (2)", "P2-seq": "P2-seq pipelines, sequential alignment, CardioCCC (2)"}[fm]
        lab = re.sub(r"\|(seq|first)$", lambda m: " " + {"seq": "sequential", "first": "first occurrence"}[m.group(1)], r["B"])
        la = re.sub(r"\|(seq|first)$", lambda m: " " + {"seq": "sequential", "first": "first occurrence"}[m.group(1)], r["A"])
        clean_lab = lambda t: short(t.split(" ")[0].replace("|clean", "")) + ("" if " " not in t else " " + t.split(" ", 1)[1])
        H.append((name, f"{clean_lab(la)} vs {clean_lab(lab)}", r["dF1"], r["p_boot"], r["p_holm"], "post hoc"))
rows = []
prev = None
for fam, lab, d, p_, ph, tm in H:
    if fam != prev:
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{fam}}}: {tm}}} \\\\")
        prev = fam
    rows.append(f"\\quad {lab} & {float(d):+.2f} & {float(p_):.4f} & {float(ph):.4f} & {'*' if float(ph) < 0.05 else ''} \\\\")
write("tab_all_tests.tex", r"""{\scriptsize
\begin{longtable}{p{0.63\textwidth}cccc}
\caption{All primary hypothesis tests (official three-class scoring; the scoring-sensitivity reanalyses of Table~\ref{tab:scoring} are not listed), by Holm family (number of tests in brackets), with the seed-pooled $\Delta$F1 (A $-$ B), the raw bootstrap $p$-value and the Holm-adjusted $p$-value within the family ($^{*}$ $<0.05$). The PharmaCoNER families were fixed before the tests were computed but after the preliminary experiments; the CardioCCC families were fixed before any model was trained on that corpus; the alignment families were added after the main analyses. The environment families are shown as planned (seeds resampled independently); the paired reanalysis of Table~\ref{tab:envcheck} gives the same decisions. The Qwen3 versus Llama 3.1 generative comparison appears twice: with each model's own decoding in the backbone family and with identical fixed decoding in the untuned-decoding family (the version shown in Table~\ref{tab:gap}).}\label{tab:all_tests}\\
\toprule
Comparison (A vs.\ B) & $\Delta$F1 & $p$ & $p_{\mathrm{Holm}}$ & \\
\midrule
\endfirsthead
\toprule
Comparison (A vs.\ B) & $\Delta$F1 & $p$ & $p_{\mathrm{Holm}}$ & \\
\midrule
\endhead
""" + "\n".join(rows) + r"""
\bottomrule
\end{longtable}}
""")


# ---------------------------------------------------------------- Appendix: software-environment check (E10)
ev = {}
for par in ("tc", "gen"):
    for r in csv.DictReader(open(AUD / f"e10_envcheck_{par}.csv")):
        ev[(r["family"], r["A"].split()[0])] = r
    for r in csv.DictReader(open(AUD / f"e10_envcheck_{par}_pairedenv.csv")):
        if r["family"].startswith("ENV"):
            ev[(r["family"], r["A"].split()[0])] = r  # same seed paired across environments
def dv(r):
    st_ = "$^{*}$" if r["significant"] == "yes" else ""
    return f"{float(r['dF1']):+.2f} [{float(r['CI95_low']):+.2f}, {float(r['CI95_high']):+.2f}]{st_}"
rows = []
for c in ("cima", "fda", "cimafda"):
    for e in ("e1", "e2"):
        k = f"{c}_{e}"
        rows.append(f"{CNAME[c]}, ep {e[-1]} & {dv(ev[('ENV-T', k)])} & {dv(ev[('ENV-G', k)])} & {dv(ev[('CPT-T', k)])} & {dv(ev[('CPT-G', k)])} \\\\")
write("tab_envcheck.tex", r"""\begin{table}[!htbp]
\centering
\caption{Software-environment check for Llama 3.2 3B (PharmaCoNER, three-class F1, seed-pooled; clean decoding for generation). All six continually pretrained checkpoints were retrained in the current environment with the original recipes and seeds. ENV: retrained minus original run of the same configuration. CPT: continual pretraining minus the no-continual-pretraining control, both trained in the current environment. $\Delta$F1 in percentage points with unadjusted 95\% bootstrap CI; $^{*}$ Holm-adjusted $p<0.05$ within each column (6 tests). ENV intervals pair each seed with the same seed in the other environment; the planned analysis, which resampled seeds independently (Supplementary Material, Section~S5), gives the same decisions. CPT intervals resample seeds independently, as the arms are different models. The token-classification reruns reproduced the original adapters bit for bit.}
\label{tab:envcheck}
\footnotesize
\begin{tabular}{lcccc}
\toprule
CPT corpus & ENV, TC & ENV, Gen & CPT, TC (matched) & CPT, Gen (matched) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------- Table: alignment of repeated mentions (post hoc sensitivity)
al = {}
for f_ in ("seq_alignment.csv", "e9_seq.csv"):
    for r in csv.DictReader(open(AUD / f_)):
        al[(r["family"].split(":")[0], r["A"].split("|")[1] if r["A"].startswith("gen") else r["B"].split("|")[1])] = r
def ci(r, neg=False):
    sg = -1 if neg else 1
    lo, hi = sorted((sg * float(r["CI95_low"]), sg * float(r["CI95_high"])))
    st_ = "$^{*}$" if r["significant"] == "yes" else ""
    return f"{sg * float(r['dF1']):+.2f} [{lo:+.2f}, {hi:+.2f}]{st_}"
rows = []
for corp, fa, fp, ms in (("PharmaCoNER", "A1", "P1-seq", ["llama3", "llama3_1", "llama3_2", "qwen3_8b"]), ("CardioCCC", "A2", "P2-seq", ["llama3_1", "llama3_2"])):
    for i, m in enumerate(ms):
        a, p_ = al[(fa, m)], al[(fp, m)]
        rows.append(f"{corp if i == 0 else ''} & {MNAME[m]} & {float(a['F1_B']):.2f} & {float(a['F1_A']):.2f} & {ci(a)} & {float(p_['F1_A']):.2f} & {ci(p_, neg=True)} \\\\")
    rows.append("\\addlinespace")
write("tab_alignment.tex", r"""\begin{table}[!htbp]
\centering
\caption{Sensitivity of the generative results to the alignment of repeated mentions (post hoc, clean decoding, official scoring, seed-pooled F1 in \%, common document-level gold). \emph{First}: each generated string aligned to its first occurrence (the scored pipeline). \emph{Sequential}: the $n$-th generated mention of a string aligned to its $n$-th occurrence. Gen $-$ TC: sequential generation minus the token-classification pipeline of the same backbone. $\Delta$F1 with unadjusted 95\% bootstrap CI; $^{*}$ Holm-adjusted $p<0.05$ within each family. Llama 2 and Salamandra, whose generative variants fail, are in Table~\ref{tab:all_tests}.}
\label{tab:alignment}
\footnotesize
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llccccc}
\toprule
Corpus & Backbone & \makecell{Gen,\\first} & \makecell{Gen,\\sequential} & \makecell{Sequential $-$ first\\$\Delta$F1 [95\% CI]} & TC & \makecell{Gen (sequential) $-$ TC\\$\Delta$F1 [95\% CI]} \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
