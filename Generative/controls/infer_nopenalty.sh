#!/bin/bash
# Inference-only test of the decoding hypothesis (audit/statistics_summary.md §5):
# identical adapters and decoding settings to the published runs EXCEPT
# repetition_penalty=1.0, no_repeat_ngram_size=0 and no penalized retry.
# 8 systems x 3 seeds = 24 tasks. Array index = system_idx*3 + seed_idx.
#SBATCH --job-name=inf_nopen
#SBATCH --output=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_nopenalty/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_nopenalty/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-23

set -euo pipefail
BASE_DIR=/home/gplsi/egrande/Medicamentos/Generative
NAS=/home/gplsinas/egrande/Medicamentos/Continual

set +u
source /home/gplsi/miniconda3/etc/profile.d/conda.sh
conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2
set -u
export HF_HOME=/home/gplsi/egrande/hf_cache_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi

# label | adapter dir (relative to modelsSeeded) | base model | family
SYSTEMS=(
  "base_llama2|base_control/base_llama2|meta-llama/Llama-2-7b-hf|llama2"
  "base_llama3|base_control/base_llama3|meta-llama/Meta-Llama-3-8B|llama3"
  "base_llama3_1|base_control/base_llama3_1|meta-llama/Meta-Llama-3.1-8B|llama3_1"
  "base_llama3_2|base_control/base_llama3_2|meta-llama/Llama-3.2-3B|llama3_2"
  "cont_llama2_cima_e1|continual/cont_llama2_cima_e1|${NAS}/llama2/modelCima_llama2/iter1|llama2"
  "cont_llama3_fda_e1|continual/cont_llama3_fda_e1|${NAS}/llama3/modelFDA_llama3/modelFDA_iter1|llama3"
  "cont_llama3_1_fda_e1|continual/cont_llama3_1_fda_e1|${NAS}/llama3_1/modelFDA_llama_3_1/iter1|llama3_1"
  "cont_llama3_2_cimafda_e1|continual/cont_llama3_2_cimafda_e1|${NAS}/llama3_2/modelCimaFDA_llama_3_2/model_iter1|llama3_2"
)
SEEDS=(42 1234 2025)
IFS="|" read -r label adapter model_path family <<< "${SYSTEMS[$((SLURM_ARRAY_TASK_ID / 3))]}"
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}

# Published per-family decoding settings (instruction_train_*.sh), penalties removed.
TEMPERATURE=0.17315939349886061; NUM_BEAMS=3; TOP_P=0.7005801448613161; MAX_NEW_TOKENS=860; DO_SAMPLE_FLAG=
case "${family}" in
  llama2)   MAX_NEW_TOKENS=1326; TEMPERATURE=0.3327288653275695;    NUM_BEAMS=4; TOP_P=0.8021746621540992 ;;
  llama3_2) MAX_NEW_TOKENS=1124; TEMPERATURE=0.24899144287235947;   NUM_BEAMS=3; TOP_P=0.8253425573316452 ;;
  llama3_1) MAX_NEW_TOKENS=1071; TEMPERATURE=0.0006183203210246985; NUM_BEAMS=3; TOP_P=0.70614848048016; DO_SAMPLE_FLAG=--do_sample ;;
  llama3)   MAX_NEW_TOKENS=1266; TEMPERATURE=0.06011203590107267;   NUM_BEAMS=8; TOP_P=0.9130844873923798; DO_SAMPLE_FLAG=--do_sample ;;
esac

OUT_DIR="${BASE_DIR}/modelsSeeded/nopenalty"
mkdir -p "${OUT_DIR}"
OUT_JSON="${OUT_DIR}/final_predictions_${label}_s${SEED}.jsonl"
LOG="${BASE_DIR}/modelsSeeded/logs_nopenalty/inference_${label}_s${SEED}.txt"
echo "label=${label} seed=${SEED} base=${model_path} lora=${BASE_DIR}/modelsSeeded/${adapter}_s${SEED}" | tee "${LOG}"

python "${BASE_DIR}/Instruction/infer_entities.py" \
  --base_model_path "${model_path}" \
  --lora_dir "${BASE_DIR}/modelsSeeded/${adapter}_s${SEED}" \
  --output_path "${OUT_JSON}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --temperature "${TEMPERATURE}" \
  --num_beams "${NUM_BEAMS}" \
  --top_p "${TOP_P}" \
  --repetition_penalty 1.0 \
  --no_repeat_ngram_size 0 \
  --retry_mode off \
  ${DO_SAMPLE_FLAG} \
  --max_samples 0 \
  --search_method none >> "${LOG}" 2>&1

PFX="${OUT_JSON%.*}"
{
  echo; echo "Running official PharmacoNER evaluation (raw)..."
  python "${BASE_DIR}/../PharmacoNER/Evaluacion/evaluate.py" ner "${PFX}_brat_gold" "${PFX}_brat_raw"
  echo; echo "Running official PharmacoNER evaluation (fixed)..."
  python "${BASE_DIR}/../PharmacoNER/Evaluacion/evaluate.py" ner "${PFX}_brat_gold" "${PFX}_brat_fixed"
} >> "${LOG}" 2>&1
echo "DONE $(date)" >> "${LOG}"
