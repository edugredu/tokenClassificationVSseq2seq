#!/bin/bash
# E7 (2026-12-07): new backbones Qwen3-8B-Base and Salamandra-7B, no continual pretraining.
#   Token classification: same recipe as the Llama runs (train_all_continual.sh -> llama3_pharmacoNER_31.py + inference_v2.py).
#   Generative: same 30-epoch recipe as the Llama 3.1 base control (instruction_train_base_control.sh), started from the
#   base checkpoint, then CLEAN decoding (repetition_penalty 1.0, no_repeat_ngram 0, no retry), as in E5/E6.
# One array task per model; each holds 2 GPUs and runs everything sequentially. Finished runs are skipped.
#SBATCH --job-name=e7_backbones
#SBATCH --output=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_e7/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_e7/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=140G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-1

set -uo pipefail
ROOT=/home/gplsi/egrande/Medicamentos
G=${ROOT}/Generative
MODELS=("qwen3_8b|Qwen/Qwen3-8B-Base" "salamandra_7b|BSC-LT/salamandra-7b")
IFS="|" read -r tag model_id <<< "${MODELS[$SLURM_ARRAY_TASK_ID]}"

set +u
source /home/gplsi/miniconda3/etc/profile.d/conda.sh
conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2
set -u
export HF_HOME=/home/gplsi/egrande/hf_cache_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# PharmaCoNER (script dataset) is cached in the default user cache, not in the shared model cache
export HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=/home/gplsi/egrande/.cache/huggingface/datasets HF_MODULES_CACHE=/home/gplsi/egrande/.cache/huggingface/modules
export HF_TOKEN="$(cat ~/.cache/huggingface/token)" WANDB_MODE=offline PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
LOGD=${G}/modelsSeeded/logs_e7; OUTD=${G}/modelsSeeded/e7; mkdir -p "${LOGD}" "${OUTD}/outputPrompts"
nvidia-smi

# ---- 1) token classification, 3 seeds (1 GPU)
cd "${ROOT}"
for SEED in 1234 2025 42; do
  run="runs/e7_${tag}_s${SEED}"
  if [ -f "${run}/brat_ann_pred/0.ann" ] && grep -q "F1" "outputTXTs/e7_${tag}_s${SEED}.log" 2>/dev/null; then echo "skip TC ${tag} s${SEED}"; continue; fi
  CUDA_VISIBLE_DEVICES=${GPUS[0]} MODEL_INDEX=0 MODELS_OVERRIDE="e7_${tag}|${model_id}" SEED_OVERRIDE="${SEED}" \
    PYTHON_BIN=python bash train_all_continual.sh || echo "TC ${tag} s${SEED} FAILED"
done

# ---- 2) generative, 3 seeds: train (2 GPUs) + clean inference (1 GPU)
for SEED in 1234 2025 42; do
  label="e7_${tag}_s${SEED}"; OUT_DIR="${OUTD}/${label}"; OUT_JSON="${OUTD}/outputPrompts/final_predictions_${label}.jsonl"
  if [ -f "${OUT_JSON%.*}_summary.json" ]; then echo "skip GEN ${label}"; continue; fi
  if [ ! -f "${OUT_DIR}/adapter_model.safetensors" ]; then
    CUDA_VISIBLE_DEVICES="${GPUS[0]},${GPUS[1]}" torchrun --nproc_per_node=2 --master_port=$((20000 + SLURM_JOB_ID % 20000 + SEED % 97)) \
      "${G}/Instruction/codeInstruction.py" \
      --model_path "${model_id}" \
      --train_path "${G}/Instruction/instructed_prompts_train_p0.jsonl" \
      --valid_path "${G}/Instruction/instructed_prompts_valid_p0.jsonl" \
      --template_path "${G}/Instruction/basePromptInstruction.txt" \
      --output_dir "${OUT_DIR}" \
      --per_device_train_batch_size 1 --gradient_accumulation_steps 8 --max_seq_len 2285 \
      --learning_rate 8e-5 --num_train_epochs 30 \
      --dump_prompts "${LOGD}/prompt_debug_${label}.txt" \
      --use_lora --lora_r 64 --lora_alpha 128 --lora_dropout 0.15 --bf16 \
      --evaluation_strategy steps --eval_steps 100 --max_eval_samples 50 --eval_max_new_tokens 1793 --eval_temperature 0.1 \
      --save_strategy steps --save_steps 100 --save_total_limit 1 --load_best_model_at_end \
      --metric_for_best_model entity_f1_exact --greater_is_better --warmup_ratio 0.2 --seed "${SEED}" \
      --use_fallback_chat_template --gradient_checkpointing \
      > "${LOGD}/train_${label}.txt" 2>&1 || { echo "GEN train ${label} FAILED"; continue; }
  fi
  # Clean decoding (E5/E6 setting): no repetition penalty, no n-gram blocking, no retry; deterministic 3-beam search.
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python "${G}/Instruction/infer_entities.py" \
    --base_model_path "${model_id}" --lora_dir "${OUT_DIR}" --output_path "${OUT_JSON}" \
    --max_new_tokens 1300 --num_beams 3 --repetition_penalty 1.0 --no_repeat_ngram_size 0 --retry_mode off \
    --max_samples 0 --search_method none > "${LOGD}/inference_${label}.txt" 2>&1 || { echo "GEN infer ${label} FAILED"; continue; }
  P="${OUT_JSON%.*}"
  { echo "Running official PharmacoNER evaluation (raw)..."; python "${ROOT}/PharmacoNER/Evaluacion/evaluate.py" ner "${P}_brat_gold" "${P}_brat_raw"
    echo "Running official PharmacoNER evaluation (fixed)..."; python "${ROOT}/PharmacoNER/Evaluacion/evaluate.py" ner "${P}_brat_gold" "${P}_brat_fixed"; echo DONE; } >> "${LOGD}/inference_${label}.txt" 2>&1
done
echo "ALL DONE $(date)"
