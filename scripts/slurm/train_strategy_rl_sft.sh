#!/bin/bash
#SBATCH --job-name=rl_sft
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/rl_sft_%j.out
#SBATCH --error=logs/rl_sft_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
cd ~/ACL

pip install sentence-transformers --quiet

python scripts/training/train_strategy_rl.py --mode sft \
    --dialogue_dir data/training_dialogues/ \
    --output_dir models/strategy_rl/ \
    --sft_epochs 20 --batch_size 64 --lr 3e-5

echo "=== Done! ==="
