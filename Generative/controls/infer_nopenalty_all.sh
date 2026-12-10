#!/bin/bash
# Inference-only test of the decoding hypothesis (audit/statistics_summary.md §5):
# identical adapters and decoding settings to the published runs EXCEPT
# repetition_penalty=1.0, no_repeat_ngram_size=0 and no penalized retry.
# E6: 84 runs listed in nopenalty_runs.txt.
#SBATCH --job-name=inf_nopen_all
#SBATCH --output=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_nopenalty/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_nopenalty/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-83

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

# One run per line in nopenalty_runs.txt: label|adapter_dir|base_model|family (E6: all remaining generative systems).
IFS="|" read -r label adapter_dir model_path family <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${BASE_DIR}/nopenalty_runs.txt")"
SEED=${label##*_s}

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
OUT_JSON="${OUT_DIR}/final_predictions_${label}.jsonl"
LOG="${BASE_DIR}/modelsSeeded/logs_nopenalty/inference_${label}.txt"
echo "label=${label} seed=${SEED} base=${model_path} lora=${adapter_dir}" | tee "${LOG}"

python "${BASE_DIR}/Instruction/infer_entities.py" \
  --base_model_path "${model_path}" \
  --lora_dir "${adapter_dir}" \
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
