#!/bin/bash
#SBATCH --job-name=sft_base
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/sft_base_%j.out
#SBATCH --error=logs/sft_base_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
cd ~/ACL

pip install peft --quiet

export HF_TOKEN=$(cat ~/.cache/huggingface/token 2>/dev/null || echo "")

python scripts/training/train_finetuned_baseline.py \
    --dialogue_dir data/training_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir models/finetuned_baseline/ \
    --epochs 3

echo "=== Done! ==="
