#!/bin/bash
# E9 (pre-registered, REVISION_LOG §9a): generative extraction on MultiCardioNER track 2 (Spanish).
# Train on DrugTEMIST-es chunks, select checkpoints on CardioCCC-dev chunks, decode CardioCCC-test chunks with the
# pre-existing PENALIZED and CLEAN per-backbone settings (unchanged). 2 backbones x 3 seeds = 6 tasks.
# SMOKE=1: 64 training chunks, 1 epoch, 5 dev chunks, 5 test chunks (pipeline check only).
#SBATCH --job-name=e9_gen
#SBATCH --output=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_e9/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/Generative/modelsSeeded/logs_e9/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-5
set -euo pipefail
G=/home/gplsi/egrande/Medicamentos/Generative
D=/home/gplsi/egrande/Medicamentos/Data/multicardioner/e9_gen
set +u; source /home/gplsi/miniconda3/etc/profile.d/conda.sh; conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2; set -u
export HF_HOME=/home/gplsi/egrande/hf_cache_shared HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=/home/gplsi/egrande/hf_cache_shared/hub
export TOKENIZERS_PARALLELISM=false WANDB_MODE=offline PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128
nvidia-smi
MODELS=("e9_llama3_1|meta-llama/Meta-Llama-3.1-8B|llama3_1" "e9_llama3_2|meta-llama/Llama-3.2-3B|llama3_2")
SEEDS=(42 1234 2025)
IFS="|" read -r label model_path family <<< "${MODELS[$((SLURM_ARRAY_TASK_ID / 3))]}"
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
SMOKE=${SMOKE:-0}
TRAIN=${D}/train.jsonl; EPOCHS=30; EVAL_STEPS=100; NEVAL=50; NTEST=0; TAG=""
if [ "${SMOKE}" = "1" ]; then TRAIN=${D}/train_smoke.jsonl; EPOCHS=1; EVAL_STEPS=2; NEVAL=5; NTEST=5; TAG="_smoke"; fi
OUT=${G}/modelsSeeded/e9/${label}_s${SEED}${TAG}
LOGD=${G}/modelsSeeded/logs_e9; mkdir -p "${OUT}" "${LOGD}" "${G}/modelsSeeded/e9/outputs"
PORT=$((10000 + (SLURM_JOB_ID + SLURM_ARRAY_TASK_ID) % 50000))

torchrun --nproc_per_node=2 --master_port=${PORT} ${G}/Instruction/codeInstruction.py \
  --model_path "${model_path}" --train_path "${TRAIN}" --valid_path "${D}/validation.jsonl" \
  --template_path ${G}/Instruction/basePromptInstruction_farmaco.txt --entity_types FARMACO \
  --output_dir "${OUT}" --per_device_train_batch_size 1 --gradient_accumulation_steps 8 --max_seq_len 2285 \
  --learning_rate 8e-5 --num_train_epochs ${EPOCHS} --dump_prompts "${LOGD}/prompt_debug_${label}_s${SEED}${TAG}.txt" \
  --use_lora --lora_r 64 --lora_alpha 128 --lora_dropout 0.15 --bf16 \
  --evaluation_strategy steps --eval_steps ${EVAL_STEPS} --max_eval_samples ${NEVAL} --eval_max_new_tokens 1793 --eval_temperature 0.1 \
  --save_strategy steps --save_steps ${EVAL_STEPS} --save_total_limit 1 --load_best_model_at_end \
  --metric_for_best_model entity_f1_exact --greater_is_better --warmup_ratio 0.2 --seed ${SEED} \
  --use_fallback_chat_template --gradient_checkpointing > "${LOGD}/train_${label}_s${SEED}${TAG}.txt" 2>&1

# Pre-existing per-backbone decoding settings (instruction_train_base_control.sh), unchanged.
case "${family}" in
  llama3_1) MNT=1071; TEMP=0.0006183203210246985; BEAMS=3; TOPP=0.70614848048016; RP=1.957728614827438; SAMPLE=--do_sample ;;
  llama3_2) MNT=1124; TEMP=0.24899144287235947; BEAMS=3; TOPP=0.8253425573316452; RP=1.327448913609007; SAMPLE= ;;
esac
GPU0="${CUDA_VISIBLE_DEVICES%%,*}"
for mode in penalized clean; do
  if [ "${mode}" = "penalized" ]; then DEC="--repetition_penalty ${RP} --no_repeat_ngram_size 6 --retry_mode penalized"
  else DEC="--repetition_penalty 1.0 --no_repeat_ngram_size 0 --retry_mode off"; fi
  CUDA_VISIBLE_DEVICES=${GPU0} python ${G}/Instruction/infer_entities.py \
    --base_model_path "${model_path}" --lora_dir "${OUT}" \
    --output_path "${G}/modelsSeeded/e9/outputs/${label}_${mode}_s${SEED}${TAG}.jsonl" \
    --test_path "${D}/test.jsonl" --template_path ${G}/Instruction/basePromptInstruction_farmaco.txt --entity_types FARMACO \
    --max_new_tokens ${MNT} --temperature ${TEMP} --num_beams ${BEAMS} --top_p ${TOPP} ${DEC} ${SAMPLE} \
    --max_samples ${NTEST} --search_method none > "${LOGD}/infer_${label}_${mode}_s${SEED}${TAG}.txt" 2>&1
done
echo "DONE $(date)"
