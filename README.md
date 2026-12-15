# What Limits Generative Entity Extraction from Spanish Clinical Text?

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Code, configurations, statistical analysis and test-set predictions for the paper
**"What Limits Generative Entity Extraction from Spanish Clinical Text? A Controlled Study of Decoding, Continual Pretraining and Token Classification with Open Decoder-Only LLMs"** (Grande, Muñoz, Gutiérrez, Saquete and Mitkov; under review).

The study compares, on the [PharmaCoNER](https://temu.bsc.es/pharmaconer/) Spanish clinical NER benchmark:
- **token classification** with decoder-only LLMs (LoRA + linear head) and a Spanish clinical encoder;
- **generative extraction** (LoRA instruction tuning to output a JSON list of entities);
- **continual pretraining** of Llama models on public pharmacological corpora (CIMA, DailyMed), against matched controls;
- **two decoding configurations** for the generative models (with and without anti-repetition penalties).

Backbones: Llama 2 7B, Llama 3 8B, Llama 3.1 8B, Llama 3.2 3B, Qwen3 8B Base, Salamandra 7B, and `PlanTL-GOB-ES/roberta-base-biomedical-clinical-es`.

## Repository structure

```
Data/
  mixData.py                         # Build the combined CIMA+DailyMed corpus

Continual/                           # Continual pretraining (Lightning Fabric, FSDP)
  preprocessing_causal_lm.py         # Tokenisation into 2,048-token windows (512 overlap)
  fabric_code_llama.py               # Training loop
  convert_fabric_to_hf_models.py     # Export checkpoints to Hugging Face format
  llama_model.json, runContinual.sh, runConversion.sh, models/, utils/

TokenClassification/
  llama_pharmacoNER_tc.py            # Token classification (Llama, Qwen3, Salamandra): LoRA + linear head
  encoder_pharmaconer.py             # Encoder baseline (RoBERTa-bio-clinical-es), same splits and scoring
  tokcls_controls.slurm              # Base-checkpoint Llama 3.2 baseline + encoder runs
  llama_pharmacoNER.py, modeling_llama.py, inference.py, runTraining.sh   # original scripts

Generative/
  codeInstruction.py                 # Instruction tuning (TRL SFT, LoRA r=64)
  infer_entities.py                  # Inference, JSON parsing, label normalisation, offset alignment
                                     #   --repetition_penalty / --no_repeat_ngram_size / --retry_mode {penalized,off}
  basePromptInstruction.txt          # Prompt (Spanish)
  controls/
    instruction_train_base_control.sh    # Base-start controls (30 epochs, no continual pretraining)
    instruction_train_instruct30.sh      # Instruct-start controls (30 epochs)
    instruction_train_continued_models.sh# Continually pretrained checkpoints (30 epochs)
    infer_nopenalty.sh, infer_nopenalty_all.sh  # Clean decoding (no penalties, no retry) on the same adapters
    e7_new_backbones.sh                  # Qwen3 8B and Salamandra 7B (token classification + generative)
    infer_uniform.sh                     # Base-start Llama adapters with fixed untuned clean decoding
  run*.sh, lengthAnalysis.py, prompts.ipynb    # original scripts

Analysis/
  bootstrap_stats.py                 # Document-level hierarchical bootstrap (docs x seeds) + Holm correction
  autofix_ablation.py                # Contribution of each generative post-processing step
  nopenalty_compare.py               # Penalized vs clean decoding diagnostics
  corpus_tokens.py                   # Continual pretraining token budget
  decoding_bootstrap.py              # Paired bootstrap: clean vs penalized decoding
  uniform_compare.py                 # Untuned clean decoding vs tuned clean and penalized
  generative_diagnostics.py          # Post-processing decomposition, JSON failures, CPT effect on parsed documents
  make_tables.py                     # Generates every results table of the paper
  export_predictions.py              # Builds the Predictions/ folder
  results/                           # Bootstrap results, per-type scores and diagnostics (CSV / Markdown)

Predictions/                         # Test-set predictions of every system and seed (gzipped TSV: file, type, start, end, text)
                                     # TC offsets are word indices within the sentence; generative offsets are characters.
                                     # Some Llama 2 clean-decoding files are empty: those runs produced no parsable entities.
  token_classification/              # <system>_s<seed>.tsv.gz
  generative_clean/                  # scored predictions + raw model outputs (*.raw.jsonl.gz)
  generative_penalized/              # same adapters, original penalized decoding
  generative_clean_untuned/          # base-start Llama adapters, fixed untuned clean decoding (robustness check)
```

## Reproducing the analysis

`bootstrap_stats.py` reads the BRAT outputs from our experiment folder layout (`ROOT` at the top of the script) and caches
per-document counts; `make_tables.py` builds the LaTeX tables from those results (paths at the top of the script). The exported predictions in
`Predictions/` contain the same system outputs in a flat format.

```bash
pip install -r requirements.txt
python Analysis/bootstrap_stats.py --decoding clean --drop_unclear   # official 3-class scoring (primary)
python Analysis/bootstrap_stats.py --decoding clean                  # 4-class scoring (UNCLEAR kept)
python Analysis/make_tables.py
```

The training and inference scripts were run on a Slurm cluster with NVIDIA A100 40GB GPUs. They contain absolute paths
to our cluster that must be adapted. Set your Hugging Face token with `huggingface-cli login`; no credentials are
included in this repository.

## Environment

`environment_lock.txt` pins the Python packages used for the December 2026 runs and all analyses; `model_revisions.txt` lists the Hugging Face commit of every model.

## Data

PharmaCoNER, CIMA and DailyMed are public, but their texts are not redistributed here. Obtain them from the official sources:
[PharmaCoNER](https://temu.bsc.es/pharmaconer/), [CIMA](https://cima.aemps.es/), [DailyMed](https://dailymed.nlm.nih.gov/).
The prediction files contain only system outputs (entity strings and offsets) and raw generated text.

## License

MIT (code). Model weights are subject to the licenses of their original providers.

## Pre-registered replication on CardioCCC (MultiCardioNER drug track)

`Replication_CardioCCC/` reproduces the replication reported in the paper: train on DrugTEMIST-es, select checkpoints on
CardioCCC-dev, test on CardioCCC-test (MultiCardioNER v3, Zenodo 10.5281/zenodo.11368861, CC-BY 4.0; not redistributed here).
- `convert_e9.py`: builds the generative chunks (≤900 tokens of whole sentences), the sentence-level token-classification
  dataset with character offsets, and the document-level gold.
- `e9_gen.sh` / `e9_tc.slurm`: Slurm jobs (generative: training + penalized and clean decoding; token classification and encoder).
- `e9_tc_predict.py`: maps token-classifier predictions back to document character spans.
- `e9_score.py`: document-level scoring and the pre-registered bootstrap tests.
- Prompt: `Generative/basePromptInstruction_farmaco.txt`. The generative scripts take `--entity_types FARMACO`,
  `--test_path` and `--template_path`; the token-classification scripts take `--dataset_path` (defaults reproduce PharmaCoNER).
- Predictions: `Predictions/cardioccc/` (generative raw outputs and aligned entities per chunk; token-classifier BRAT files per document).

## Software-environment check (Llama 3.2)

`EnvironmentCheck/` retrains all six continually pretrained Llama 3.2 checkpoints in the current environment, in both pipelines,
with the original recipes and seeds (`e10_envcheck_gen.sh`, `e10_envcheck_tc.slurm`), and tests the environment effect and the
fully matched continual-pretraining comparison (`e10_envcheck.py`; plan in `ANALYSIS_PLAN.md`). Results: `Analysis/results/e10_envcheck_*.csv`;
predictions: `Predictions/envcheck/`.
