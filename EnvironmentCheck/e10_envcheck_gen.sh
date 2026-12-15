#!/bin/bash
# E10 (REVISION_LOG §10): Llama 3.2 3B generative CPT runs retrained in the CURRENT environment, same 30-epoch recipe as
# instruction_train_base_control.sh / instruction_train_continued_models.sh, then CLEAN decoding (infer_nopenalty.sh settings).
# 6 CPT checkpoints x 3 seeds = 18 tasks.
#SBATCH --job-name=e10_gen
#SBATCH --output=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_envcheck/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_envcheck/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-17
set -euo pipefail
G=/home/gplsi/egrande/Medicamentos/Generative
NAS=/home/gplsinas/egrande/Medicamentos/Continual/llama3_2
set +u; source /home/gplsi/miniconda3/etc/profile.d/conda.sh; conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2; set -u
export HF_HOME=/home/gplsi/egrande/hf_cache_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=/home/gplsi/egrande/hf_cache_shared/hub
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
nvidia-smi
CFGS=("cima_e1|${NAS}/modelCima_llama_3_2/model_iter1" "cima_e2|${NAS}/modelCima_llama_3_2/model_iter2"
      "fda_e1|${NAS}/modelFDA_llama_3_2/model_iter1" "fda_e2|${NAS}/modelFDA_llama_3_2/model_iter2"
      "cimafda_e1|${NAS}/modelCimaFDA_llama_3_2/model_iter1" "cimafda_e2|${NAS}/modelCimaFDA_llama_3_2/model_iter2")
SEEDS=(42 1234 2025)
IFS="|" read -r cfg model_path <<< "${CFGS[$((SLURM_ARRAY_TASK_ID / 3))]}"
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
label=cont_llama3_2_${cfg}
OUT=${G}/modelsSeeded/envcheck/${label}_s${SEED}
LOGD=${G}/modelsSeeded/logs_envcheck
PORT=$((10000 + (SLURM_JOB_ID + SLURM_ARRAY_TASK_ID) % 50000))
torchrun --nproc_per_node=2 --master_port=${PORT} ${G}/Instruction/codeInstruction.py \
  --model_path "${model_path}" --train_path ${G}/Instruction/instructed_prompts_train_p0.jsonl \
  --valid_path ${G}/Instruction/instructed_prompts_valid_p0.jsonl --template_path ${G}/Instruction/basePromptInstruction.txt \
  --output_dir "${OUT}" --per_device_train_batch_size 1 --gradient_accumulation_steps 8 --max_seq_len 2285 \
  --learning_rate 8e-5 --num_train_epochs 30 --dump_prompts "${LOGD}/prompt_debug_${label}_s${SEED}.txt" \
  --use_lora --lora_r 64 --lora_alpha 128 --lora_dropout 0.15 --bf16 \
  --evaluation_strategy steps --eval_steps 100 --max_eval_samples 50 --eval_max_new_tokens 1793 --eval_temperature 0.1 \
  --save_strategy steps --save_steps 100 --save_total_limit 1 --load_best_model_at_end \
  --metric_for_best_model entity_f1_exact --greater_is_better --warmup_ratio 0.2 --seed ${SEED} \
  --use_fallback_chat_template --gradient_checkpointing > "${LOGD}/train_${label}_s${SEED}.txt" 2>&1
# Clean decoding with the Llama 3.2 per-backbone settings (infer_nopenalty.sh); single GPU (tied embeddings)
GPU0="${CUDA_VISIBLE_DEVICES%%,*}"
CUDA_VISIBLE_DEVICES=${GPU0} python ${G}/Instruction/infer_entities.py --base_model_path "${model_path}" --lora_dir "${OUT}" \
  --output_path "${G}/modelsSeeded/envcheck/outputs/final_predictions_${label}_s${SEED}.jsonl" \
  --max_new_tokens 1124 --temperature 0.24899144287235947 --num_beams 3 --top_p 0.8253425573316452 \
  --repetition_penalty 1.0 --no_repeat_ngram_size 0 --retry_mode off --max_samples 0 --search_method none \
  > "${LOGD}/infer_${label}_s${SEED}.txt" 2>&1
echo "DONE $(date)"
