#!/bin/bash
#SBATCH --job-name=gen_dial
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/gen_dial_%j.out
#SBATCH --error=logs/gen_dial_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent

cd ~/ACL

python scripts/data_generation/generate_training_dialogues.py \
    --api_key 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 \
    --persona_dir data/personas/ \
    --output_dir data/training_dialogues/ \
    --n_dialogues 500 \
    --start_from 6

echo "=== Done! ==="
