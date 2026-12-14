# Analysis plan of the CardioCCC replication (written 2026-12-11, before any E9 training or inference; data downloaded but no model run on it)
- **Data:** MultiCardioNER v3 (Zenodo 10.5281/zenodo.11368861, CC-BY 4.0), track 2, Spanish. Train: DrugTEMIST-es (1,000 SPACCC documents,
  FARMACO). Checkpoint selection: 50 CardioCCC-dev documents (same rule as PharmaCoNER: exact-match entity F1). Test: CardioCCC-test
  (250 documents). The single PROCEDIMIENTO annotation in the test set is dropped. Scoring: strict span match on FARMACO, micro P/R/F1,
  document-level character offsets for BOTH pipelines (token-classifier predictions mapped back to characters), so both use the same gold.
- **Systems (3 seeds each: 42, 1234, 2025):** generative Llama 3.1 8B and Llama 3.2 3B from the base checkpoint, same 30-epoch recipe;
  token classification with the same two backbones, same recipe; encoder RoBERTa-bio-clin-es, same recipe as on PharmaCoNER.
- **Decoding:** the existing per-backbone penalized and clean configurations for Llama 3.1 and 3.2, reused unchanged; nothing retuned.
  Prompt: same template, only the entity-type definitions replaced by FARMACO (summarized from the DrugTEMIST guidelines); frozen before training.
- **Primary outcomes and Holm families (fixed now):**
  D2 decoding: clean vs penalized, 2 comparisons (paired bootstrap, adapters resampled jointly).
  P2 pipelines: TC vs generative (clean), 2 comparisons.
  N2 encoder: encoder vs TC Llama 3.1, encoder vs TC Llama 3.2, 2 comparisons.
- **Expectation:** the decoding effect replicates (clean > penalized), possibly smaller with a single label. The result is reported
  whatever its direction. Length limits are checked before training; any truncation decision is recorded here before training.
- **Length decision (recorded 2026-12-11, before training):** CardioCCC documents are long (prompt+document > 2,285 tokens for 178/250 test
  documents; 5 gold outputs > 1,071 tokens). To keep the pre-registered max lengths and decoding settings unchanged, every document
  (train, dev, test) is split into consecutive chunks of whole sentences of at most 900 Llama-3 tokens of document text; the generative model
  processes each chunk, offsets are shifted back and predictions merged per document. Alignment (first verbatim occurrence) is done within
  the chunk. Token classification is sentence-level as before. Scoring is unchanged (document-level gold).

