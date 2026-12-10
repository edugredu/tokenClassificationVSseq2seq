#!/usr/bin/env python3
"""Export the test-set predictions of every system and seed reported in the paper.

One gzipped TSV per (system, seed) with columns: file, type, start, end, text.
- token classification: `file` is the PharmaCoNER sentence id; start/end are word indices within the sentence (as scored)
- generative: `file` is doc_<sample_id>; offsets after string alignment (the scored predictions)
Generative runs additionally get <name>.raw.jsonl.gz with the raw model output per document
(sample_id, raw_response, valid_json, retry_used); the input text is not redistributed.

Usage: python export_predictions.py --root /path/to/experiments --out ../Predictions
"""
import argparse
import gzip
import json
from pathlib import Path

MODELS = ["llama2", "llama3", "llama3_1", "llama3_2"]
CORPORA = ["cima", "fda", "cimafda"]
SEEDS = ["42", "1234", "2025"]
INSTR6 = {"llama2": "llama-2-7b-chat-hf-lora-optimal", "llama3": "Meta-Llama-3-8B-Instruct-lora-optimal",
          "llama3_1": "llama-3.1-8B-Instruct-lora-optimal", "llama3_2": "llama-3.2-3b-instruct-lora-optimal"}


def ann_rows(pred_dir):
    for f in sorted(pred_dir.glob("*.ann")):
        for line in f.read_text().splitlines():
            if line.startswith("T"):
                _, span, text = line.split("\t")
                typ, s, e = span.split()[:3]
                yield f"{f.stem}\t{typ}\t{s}\t{e}\t{text}\n"


def dump(out, name, pred_dir, jsonl=None):
    with gzip.open(out / f"{name}.tsv.gz", "wt") as fh:
        fh.write("file\ttype\tstart\tend\ttext\n")
        fh.writelines(ann_rows(pred_dir))
    if jsonl is not None and jsonl.exists():
        with gzip.open(out / f"{name}.raw.jsonl.gz", "wt") as fh:
            for line in open(jsonl):
                d = json.loads(line)
                fh.write(json.dumps({k: d.get(k) for k in ("sample_id", "raw_response", "valid_json", "retry_used")},
                                    ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    G = a.root / "Generative/modelsSeeded"
    tc_out, gc_out, gp_out = (a.out / d for d in ("token_classification", "generative_clean", "generative_penalized"))
    for d in (tc_out, gc_out, gp_out):
        d.mkdir(parents=True, exist_ok=True)

    tc = {f"{m}_baseline": ("basefix_llama3_2" if m == "llama3_2" else f"base_{m}") for m in MODELS}
    tc.update({f"{m}_{c}_{e}": f"{m}_{c}_{e}" for m in MODELS for c in CORPORA for e in ("e1", "e2")})
    tc.update({"encoder_roberta_bio_clin": "encoder_roberta_bio_clin_es", "qwen3_8b_baseline": "e7_qwen3_8b",
               "salamandra_7b_baseline": "e7_salamandra_7b"})
    for name, lab in tc.items():
        for s in SEEDS:
            dump(tc_out, f"{name}_s{s}", a.root / f"runs/{lab}_s{s}/brat_ann_pred")

    gen = {}  # name -> (clean label, penalized dir, penalized label, penalized seeds)
    for m in MODELS:
        gen[f"{m}_base_control"] = (f"base_{m}", "base_control/outputPrompts", f"base_{m}", SEEDS)
        gen[f"{m}_instruct30"] = (f"instr30_{m}", "instruct30/outputPrompts", f"instr30_{m}", SEEDS)
        gen[f"{m}_instruct6"] = (f"instr6_{m}", "outputPrompts", INSTR6[m], ["1", "2", "3"])
        for c in CORPORA:
            for e in ("e1", "e2"):
                gen[f"{m}_{c}_{e}"] = (f"cont_{m}_{c}_{e}", "continual/outputPrompts", f"cont_{m}_{c}_{e}", SEEDS)
    for name, (clab, pdir, plab, pseeds) in gen.items():
        for s in pseeds:  # clean re-inference keeps the original run numbering
            base = G / f"nopenalty/final_predictions_{clab}_s{s}"
            tag = f"run{s}" if pseeds is not SEEDS else f"s{s}"
            dump(gc_out, f"{name}_{tag}", Path(f"{base}_brat_fixed"), Path(f"{base}.jsonl"))
        for s in pseeds:  # the original instruct-6 runs are numbered run1-run3
            base = G / f"{pdir}/final_predictions_{plab}_s{s}"
            tag = f"run{s}" if pseeds is not SEEDS else f"s{s}"
            dump(gp_out, f"{name}_{tag}", Path(f"{base}_brat_fixed"), Path(f"{base}.jsonl"))
    for nb in ("qwen3_8b", "salamandra_7b"):
        for s in SEEDS:
            base = G / f"e7/outputPrompts/final_predictions_e7_{nb}_s{s}"
            dump(gc_out, f"{nb}_base_control_s{s}", Path(f"{base}_brat_fixed"), Path(f"{base}.jsonl"))


if __name__ == "__main__":
    main()
