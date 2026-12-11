#!/bin/bash
# Robustness check for the decoding-search question (AI review 2, major #1):
# base-start Llama adapters decoded with the SAME untuned clean configuration used for Qwen3/Salamandra
# (deterministic 3-beam search, 1,300 new tokens, no repetition penalty, no n-gram blocking, no retry).
# No parameter comes from the preliminary decoding search. 4 models x 3 seeds = 12 tasks.
#SBATCH --job-name=inf_uniform
#SBATCH --output=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_uniform/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_uniform/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-11

set -euo pipefail
BASE_DIR=/home/gplsi/egrande/Medicamentos/Generative
set +u
source /home/gplsi/miniconda3/etc/profile.d/conda.sh
conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2
set -u
export HF_HOME=/home/gplsi/egrande/hf_cache_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

SYSTEMS=(
  "base_llama2|meta-llama/Llama-2-7b-hf"
  "base_llama3|meta-llama/Meta-Llama-3-8B"
  "base_llama3_1|meta-llama/Meta-Llama-3.1-8B"
  "base_llama3_2|meta-llama/Llama-3.2-3B"
)
SEEDS=(42 1234 2025)
IFS="|" read -r label model_path <<< "${SYSTEMS[$((SLURM_ARRAY_TASK_ID / 3))]}"
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
OUT_JSON="${BASE_DIR}/modelsSeeded/uniform/final_predictions_${label}_s${SEED}.jsonl"
LOG="${BASE_DIR}/modelsSeeded/logs_uniform/inference_${label}_s${SEED}.txt"
echo "label=${label} seed=${SEED}" | tee "${LOG}"

python "${BASE_DIR}/Instruction/infer_entities.py" \
  --base_model_path "${model_path}" \
  --lora_dir "${BASE_DIR}/modelsSeeded/base_control/${label}_s${SEED}" \
  --output_path "${OUT_JSON}" \
  --max_new_tokens 1300 --num_beams 3 --repetition_penalty 1.0 --no_repeat_ngram_size 0 --retry_mode off \
  --max_samples 0 --search_method none >> "${LOG}" 2>&1
echo "DONE $(date)" >> "${LOG}"
