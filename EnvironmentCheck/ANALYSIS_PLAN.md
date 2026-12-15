# Analysis plan of the software-environment check written 2026-12-14 before any E10 run
**Problem confirmed from file dates:** generative CPT adapters were trained in Jan 2026 (old environment), whereas the generative
base-start controls and 30-epoch instruct runs were trained in Dec 2026 (current environment: Transformers 4.56, PEFT 0.16, TRL 0.22);
the Llama 3.2 token-classification baseline (basefix, Nov 2026) is also current-environment while its CPT runs are Jan 2026.
Token classification for Llama 2/3/3.1 is matched (all Jan 2026). Inference for all generative systems ran in the current environment.
**Runs (current environment, identical recipes, seeds 42/1234/2025):** Llama 3.2 3B, all 6 CPT checkpoints (CIMA/DailyMed/CIMA+DailyMed × ep1/ep2):
 - generative: 30-epoch recipe of instruction_train_base_control.sh, then CLEAN decoding (infer_nopenalty settings for llama3_2) → 18 runs;
 - token classification: llama3_pharmacoNER_31.py recipe of train_all_continual.sh + inference_v2.py → 18 runs.
**Families (Holm within each; seeds resampled independently since these are separate training runs):**
 ENV-G (6): generative CPT current env vs the same config trained in the old env (clean decoding both).
 ENV-T (6): token classification CPT current env vs old env.
 CPT-G (6): generative CPT (current env) vs base-start control (current env)  → fully matched CPT test for Llama 3.2.
 CPT-T (6): token-classification CPT (current env) vs basefix baseline (current env).
**Expectation:** environment differences small (no significant ENV effects) and the CPT conclusion for Llama 3.2 unchanged
(no significant gain). All results are reported whatever their direction.
- 2026-12-14: E10 submitted (Generative/e10_envcheck_gen.sh, e10_envcheck_tc.slurm). Outputs: Generative/modelsSeeded/envcheck/, runs/envcheck_llama3_2_*.
  Job ids: e10_gen 135466_[0-17], e10_tc 135467_[0-17].
- 2026-12-14 (review 4, text fixes done while E10 runs): abstract qualifies non-significant gaps and reports the encoder on common gold
  (90.4/91.4); "crossed" bootstrap wording; 6-vs-30 claim narrowed to recipes (cadence + environment); Qwen3 "no difference detected";
  post-processing as numbered steps + example; denominators (750 document-seed outputs); Table A.12 caption; new longtable Table A.13
  with all 110 tests (family, raw p, Holm p, timing); supplement S4 timing (Slurm) + deviation table; heading "largest factor among those studied".
  Pending E10: wording of the continual-pretraining controls ("differs in nothing else") and the environment provenance.

