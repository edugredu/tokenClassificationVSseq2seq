#!/bin/bash
# Token-classification controls requested after the Neurocomputing review.
#   tasks 0-2: Llama-3.2-3B *base* baseline (the original base_llama3_2 runs used
#              Llama-3.2-3B-Instruct, whereas the continual checkpoints start from
#              the base model) -> seeds 1234, 2025, 42
#   tasks 3-5: encoder baseline (R2.7), Spanish biomedical-clinical RoBERTa -> same seeds
#SBATCH --job-name=tokcls_ctrl
#SBATCH --output=/home/gplsi/egrande/Medicamentos/outputTXTs/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/outputTXTs/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-5

set -euo pipefail
cd /home/gplsi/egrande/Medicamentos

set +u
source /home/gplsi/miniconda3/etc/profile.d/conda.sh
conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2
set -u
export PYTHONUNBUFFERED=1
export WANDB_MODE=offline
export HF_TOKEN="$(cat ~/.cache/huggingface/token)"
nvidia-smi

SEEDS=(1234 2025 42)
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}

if [ "${SLURM_ARRAY_TASK_ID}" -lt 3 ]; then
  MODEL_INDEX=0 MODELS_OVERRIDE="basefix_llama3_2|meta-llama/Llama-3.2-3B" SEED_OVERRIDE="${SEED}" \
    PYTHON_BIN=python bash train_all_continual.sh
else
  RUN="runs/encoder_roberta_bio_clin_es_s${SEED}"
  python encoder_pharmaconer.py --seed "${SEED}" --output_dir "${RUN}" \
    > "outputTXTs/encoder_roberta_bio_clin_es_s${SEED}.log" 2>&1
fi
