#!/bin/bash
#SBATCH --job-name=gen_pcs
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/gen_pcs_%j.out
#SBATCH --error=logs/gen_pcs_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
cd ~/ACL

python scripts/data_generation/generate_pcs_annotations.py \
    --api_key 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 \
    --dialogue_dir data/training_dialogues/ \
    --output_dir data/pcs_annotations/

echo "=== Done! ==="
