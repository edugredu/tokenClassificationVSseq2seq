#!/bin/bash
# E9 (pre-registered, REVISION_LOG §9a): token classification on MultiCardioNER track 2 (Spanish).
# Train DrugTEMIST-es sentences, select on CardioCCC-dev, predict CardioCCC-test -> document-level char spans.
# tasks 0-2 Llama 3.1 8B, 3-5 Llama 3.2 3B (same recipe as PharmaCoNER), 6-8 encoder RoBERTa-bio-clin-es.
# SMOKE=1 runs one epoch (pipeline check only).
#SBATCH --job-name=e9_tc
#SBATCH --output=/home/gplsi/egrande/Medicamentos/outputTXTs/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/outputTXTs/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-8
set -euo pipefail
cd /home/gplsi/egrande/Medicamentos
set +u; source /home/gplsi/miniconda3/etc/profile.d/conda.sh; conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2; set -u
export PYTHONUNBUFFERED=1 WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
DS=/home/gplsi/egrande/Medicamentos/Data/multicardioner/e9_tc
SEEDS=(42 1234 2025)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
G=$((SLURM_ARRAY_TASK_ID / 3))
SMOKE=${SMOKE:-0}; TAG=""; EP=2; EPENC=10
if [ "${SMOKE}" = "1" ]; then TAG="_smoke"; EP=1; EPENC=1; fi
nvidia-smi
if [ "${G}" -lt 2 ]; then
  export HF_HOME=/home/gplsi/egrande/hf_cache_shared
  MODEL=$([ "${G}" = 0 ] && echo meta-llama/Meta-Llama-3.1-8B || echo meta-llama/Llama-3.2-3B)
  LABEL=$([ "${G}" = 0 ] && echo e9_tc_llama3_1 || echo e9_tc_llama3_2)
  python llama3_pharmacoNER_31.py --model_id "${MODEL}" --dataset_path "${DS}" --run_id "${LABEL}" \
    --output_dir "runs/${LABEL}_s${SEED}${TAG}" --max_length 256 --epochs ${EP} --learning_rate 1e-4 --lora_r 12 \
    --seed "${SEED}" --per_device_train_batch_size 8 --per_device_eval_batch_size 8 --gradient_accumulation_steps 2 \
    > "outputTXTs/${LABEL}_s${SEED}${TAG}.log" 2>&1
else
  python encoder_pharmaconer.py --dataset_path "${DS}" --seed "${SEED}" --epochs ${EPENC} \
    --output_dir "runs/e9_encoder_s${SEED}${TAG}" > "outputTXTs/e9_encoder_s${SEED}${TAG}.log" 2>&1
fi
echo "DONE $(date)"
