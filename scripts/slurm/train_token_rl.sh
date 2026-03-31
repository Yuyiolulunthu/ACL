#!/bin/bash
#SBATCH --job-name=tok_rl
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00
#SBATCH --output=logs/tok_rl_%j.out
#SBATCH --error=logs/tok_rl_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
cd ~/ACL

pip install trl --quiet

python scripts/training/train_token_rl_baseline.py \
    --sft_model_dir models/finetuned_baseline/ \
    --pcs_model_dir models/pcs_classifier/ \
    --dialogue_dir data/training_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir models/token_rl_baseline/

echo "=== Done! ==="
