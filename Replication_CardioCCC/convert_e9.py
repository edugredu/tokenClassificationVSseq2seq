#!/usr/bin/env python3
"""E9 data conversion (pre-registered in Paper_Neurocomputing/REVISION_LOG.md, section 9a).

MultiCardioNER track 2, Spanish: train DrugTEMIST-es, dev CardioCCC-es (checkpoint selection), test CardioCCC-es.
All offsets refer to the raw .txt files. Outputs:
  e9_gold/{split}/<doc>.ann                FARMACO gold per document (scoring for both pipelines)
  e9_gen/{split}.jsonl + {split}_map.json  generative chunks {INPUT_TEXT, assistant} and chunk -> (doc, char offset)
  e9_tc/                                   DatasetDict (save_to_disk): sentence tokens, BIO tags, doc_id, token char offsets
Sentences are never split inside a gold entity. Generative chunks are consecutive whole sentences with at most
MAX_CHUNK_TOKENS Llama-3 tokens of document text. The script asserts that every gold entity survives in both formats.
"""
import json
import re
from pathlib import Path

from datasets import ClassLabel, Dataset, DatasetDict, Features, Sequence, Value
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "multicardioner_train+dev+test+bg+mappings_240528/track2"
SPLITS = {"train": "drugtemist_train", "validation": "cardioccc_dev", "test": "cardioccc_test"}
MAX_CHUNK_TOKENS = 900
LABELS = ["O", "B-FARMACO", "I-FARMACO"]
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ0-9¿¡(\"«])")


def read_ann(path):
    ents = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("T"):
            continue
        _, span, text = line.split("\t")
        typ, s, e = span.split()[0], int(span.split()[1]), int(span.split()[-1])
        if typ == "FARMACO":  # the single PROCEDIMIENTO annotation of the test set is dropped (pre-registered)
            ents.append({"text": text, "type": typ, "start": s, "end": e})
    return sorted(ents, key=lambda x: (x["start"], x["end"]))


def sentences(text, ents):
    """(start, end) spans of sentences; never split inside an entity; empty lines dropped."""
    cuts = {0, len(text)}
    for m in re.finditer(r"\n+", text):
        cuts.update((m.start(), m.end()))
    for m in SENT_END_RE.finditer(text):
        cuts.update((m.start(), m.end()))
    inside = lambda c: any(e["start"] < c < e["end"] for e in ents)
    cuts = sorted(c for c in cuts if not inside(c))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        seg = text[a:b]
        if seg.strip():
            lead = len(seg) - len(seg.lstrip())
            trail = len(seg.rstrip())
            out.append((a + lead, a + trail))
    return out


def main():
    tok = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
    tc = {}
    report = {}
    for split, folder in SPLITS.items():
        bdir = SRC / folder / "es" / "brat"
        gold_dir = ROOT / "e9_gold" / split
        gold_dir.mkdir(parents=True, exist_ok=True)
        gen_rows, gen_map = [], []
        tc_rows = {"id": [], "doc_id": [], "tokens": [], "ner_tags": [], "offsets": []}
        n_ents = lost_tc = lost_gen = misaligned = 0
        for txt in sorted(bdir.glob("*.txt")):
            doc = txt.stem
            text = txt.read_text(encoding="utf-8")
            ents = read_ann(txt.with_suffix(".ann"))
            n_ents += len(ents)
            for e in ents:
                assert text[e["start"]:e["end"]] == e["text"], (doc, e)
            (gold_dir / f"{doc}.ann").write_text(
                "".join(f"T{i + 1}\t{e['type']} {e['start']} {e['end']}\t{e['text']}\n" for i, e in enumerate(ents)), encoding="utf-8")
            sents = sentences(text, ents)
            # ---- token classification: one example per sentence
            covered = set()
            for si, (a, b) in enumerate(sents):
                toks = [(m.start() + a, m.end() + a, m.group()) for m in TOKEN_RE.finditer(text[a:b])]
                tags = ["O"] * len(toks)
                for ei, e in enumerate(ents):
                    if not (a <= e["start"] and e["end"] <= b):
                        continue
                    idx = [i for i, (s, t, _) in enumerate(toks) if s >= e["start"] and t <= e["end"]]
                    if not idx:
                        continue
                    if toks[idx[0]][0] != e["start"] or toks[idx[-1]][1] != e["end"]:
                        misaligned += 1  # entity boundary inside a token: unrecoverable for token classification
                        continue
                    tags[idx[0]] = "B-FARMACO"
                    for i in idx[1:]:
                        tags[i] = "I-FARMACO"
                    covered.add(ei)
                tc_rows["id"].append(f"{doc}_{si}")
                tc_rows["doc_id"].append(doc)
                tc_rows["tokens"].append([t for _, _, t in toks])
                tc_rows["ner_tags"].append([LABELS.index(t) for t in tags])
                tc_rows["offsets"].append([[s, t] for s, t, _ in toks])
            lost_tc += len(ents) - len(covered)
            # ---- generative: chunks of whole sentences
            chunks, cur = [], []
            for a, b in sents:
                cand = cur + [(a, b)]
                ntok = len(tok(text[cand[0][0]:cand[-1][1]], add_special_tokens=False)["input_ids"])
                if cur and ntok > MAX_CHUNK_TOKENS:
                    chunks.append(cur)
                    cur = [(a, b)]
                else:
                    cur = cand
            if cur:
                chunks.append(cur)
            in_chunk = 0
            for ch in chunks:
                c0, c1 = ch[0][0], ch[-1][1]
                ce = [{"text": e["text"], "type": e["type"], "start": e["start"] - c0, "end": e["end"] - c0}
                      for e in ents if c0 <= e["start"] and e["end"] <= c1]
                in_chunk += len(ce)
                gen_rows.append({"INPUT_TEXT": text[c0:c1], "assistant": ce})
                gen_map.append({"chunk": len(gen_rows) - 1, "doc_id": doc, "offset": c0})
            lost_gen += len(ents) - in_chunk
        gdir = ROOT / "e9_gen"
        gdir.mkdir(exist_ok=True)
        with open(gdir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in gen_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        json.dump(gen_map, open(gdir / f"{split}_map.json", "w"))
        tc[split] = Dataset.from_dict(tc_rows, features=Features({
            "id": Value("string"), "doc_id": Value("string"), "tokens": Sequence(Value("string")),
            "ner_tags": Sequence(ClassLabel(names=LABELS)), "offsets": Sequence(Sequence(Value("int32")))}))
        lens = [len(tok(r["INPUT_TEXT"], add_special_tokens=False)["input_ids"]) for r in gen_rows]
        report[split] = {"docs": len(list(bdir.glob("*.txt"))), "entities": n_ents, "sentences": len(tc_rows["id"]),
                         "chunks": len(gen_rows), "max_chunk_tokens": max(lens), "lost_gen": lost_gen,
                         "lost_tc_misaligned": misaligned, "lost_tc_total": lost_tc,
                         "max_sentence_tokens_llama": max(len(tok(" ".join(t), add_special_tokens=False)["input_ids"]) for t in tc_rows["tokens"])}
        print(split, report[split], flush=True)
        assert lost_gen == 0, "generative chunks lost gold entities"
    DatasetDict(tc).save_to_disk(str(ROOT / "e9_tc"))
    json.dump(report, open(ROOT / "e9_conversion_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
