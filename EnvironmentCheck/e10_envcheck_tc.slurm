#!/bin/bash
# E10 (REVISION_LOG §10): Llama 3.2 3B token-classification CPT runs retrained in the CURRENT environment,
# same recipe as train_all_continual.sh (llama3_pharmacoNER_31.py + inference_v2.py). 6 checkpoints x 3 seeds = 18 tasks.
#SBATCH --job-name=e10_tc
#SBATCH --output=/home/gplsi/egrande/Medicamentos/outputTXTs/%x-%A_%a.out
#SBATCH --error=/home/gplsi/egrande/Medicamentos/outputTXTs/%x-%A_%a.err
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-17
set -euo pipefail
cd /home/gplsi/egrande/Medicamentos
set +u; source /home/gplsi/miniconda3/etc/profile.d/conda.sh; conda activate /home/gplsi/egrande/.conda/envs/medicamentos_v2; set -u
export PYTHONUNBUFFERED=1 WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_DATASETS_CACHE=$HOME/.cache/huggingface/datasets HF_MODULES_CACHE=$HOME/.cache/huggingface/modules
NAS=/home/gplsinas/egrande/Medicamentos/Continual/llama3_2
CFGS=("cima_e1|${NAS}/modelCima_llama_3_2/model_iter1" "cima_e2|${NAS}/modelCima_llama_3_2/model_iter2"
      "fda_e1|${NAS}/modelFDA_llama_3_2/model_iter1" "fda_e2|${NAS}/modelFDA_llama_3_2/model_iter2"
      "cimafda_e1|${NAS}/modelCimaFDA_llama_3_2/model_iter1" "cimafda_e2|${NAS}/modelCimaFDA_llama_3_2/model_iter2")
SEEDS=(42 1234 2025)
IFS="|" read -r cfg MODEL <<< "${CFGS[$((SLURM_ARRAY_TASK_ID / 3))]}"
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID % 3))]}
LABEL=envcheck_llama3_2_${cfg}_s${SEED}
nvidia-smi
python llama3_pharmacoNER_31.py --model_id "${MODEL}" --run_id "${LABEL}" --output_dir "runs/${LABEL}" --max_length 256 \
  --epochs 2 --learning_rate 1e-4 --lora_r 12 --seed "${SEED}" --per_device_train_batch_size 8 --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 2 > "outputTXTs/${LABEL}.log" 2>&1
python inference_v2.py --adapter_dir "runs/${LABEL}" --batch_size 8 --max_length 256 --save_gold >> "outputTXTs/${LABEL}.log" 2>&1
echo "DONE $(date)"
