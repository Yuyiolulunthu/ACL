#!/bin/bash
#SBATCH --job-name=pcs_cls
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/pcs_cls_%j.out
#SBATCH --error=logs/pcs_cls_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
cd ~/ACL

python scripts/training/train_pcs_classifier.py \
    --data_dir data/pcs_annotations/ \
    --output_dir models/pcs_classifier/ \
    --epochs 5 --batch_size 32 --lr 2e-5

echo "=== Done! ==="
