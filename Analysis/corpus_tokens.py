"""R2.6: token counts and optimizer steps of the continual-pretraining corpora, per tokenizer family.
Reproduces the preprocessing geometry: 2048-token windows with 512-token overlap (stride), micro-batch 1,
grad. accumulation 6, 2 GPUs (exec.sh / slurmContinual.sh) -> 12 windows per optimizer step."""
import csv, json, sys, time
from transformers import AutoTokenizer
csv.field_size_limit(10**9)
D = "/home/gplsi/egrande/Medicamentos/Data/"
CORPORA = {"CIMA (es)": (D + "cima_clean.csv", "text"), "DailyMed/FDA (en)": (D + "fdaAllWithText.csv", "Label Text")}
TOK = {"Llama 2 (32k vocab)": "meta-llama/Llama-2-7b-hf", "Llama 3/3.1/3.2 (128k vocab)": "meta-llama/Llama-3.2-3B"}
WIN, OVL, PER_STEP = 2048, 512, 1 * 6 * 2
res = {}
for cname, (path, col) in CORPORA.items():
    for tname, tid in TOK.items():
        tok = AutoTokenizer.from_pretrained(tid)
        t0, n, words, ndocs, buf = time.time(), 0, 0, 0, []
        for r in csv.DictReader(open(path, encoding="utf-8", errors="ignore")):  # streamed: constant memory
            t = r.get(col)
            if not t:
                continue
            buf.append(t); words += len(t.split()); ndocs += 1
            if len(buf) == 500:
                n += sum(len(x) for x in tok(buf, add_special_tokens=False)["input_ids"]); buf = []
        if buf:
            n += sum(len(x) for x in tok(buf, add_special_tokens=False)["input_ids"])
        texts = range(ndocs)
        windows = max(1, -(-(n - WIN) // (WIN - OVL)) + 1)
        res[f"{cname} | {tname}"] = dict(docs=len(texts), words=words, tokens=n, windows_2048=windows,
                                         tokens_seen_per_epoch=windows * WIN, optimizer_steps_per_epoch=-(-windows // PER_STEP))
        print(cname, tname, res[f"{cname} | {tname}"], f"{time.time()-t0:.0f}s", flush=True)
json.dump(res, open("/home/gplsi/egrande/Medicamentos/Paper_Neurocomputing/audit/corpus_tokens.json", "w"), indent=1)
