#!/bin/bash
#SBATCH --job-name=rl_ppo
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/rl_ppo_%j.out
#SBATCH --error=logs/rl_ppo_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
cd ~/ACL

python scripts/training/train_strategy_rl.py --mode ppo \
    --dialogue_dir data/training_dialogues/ \
    --persona_dir data/personas/ \
    --pcs_model_dir models/pcs_classifier/ \
    --pretrained models/strategy_rl/sft_policy.pt \
    --output_dir models/strategy_rl/ \
    --n_episodes 10000 --batch_size 64

echo "=== Done! ==="
