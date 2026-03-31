#!/bin/bash
#SBATCH --job-name=infer_sr
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/infer_sr_%j.out
#SBATCH --error=logs/infer_sr_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
cd ~/ACL

for METHOD in strategy_rl ablation_no_verifier ablation_no_state ablation_random; do
    echo "--- $METHOD $(date) ---"
    mkdir -p results/$METHOD
    python scripts/inference/run_all_inference.py \
        --method $METHOD \
        --model_dir models/strategy_rl/ \
        --base_model models/finetuned_baseline/ \
        --dialogue_dir data/held_out_dialogues/ \
        --persona_dir data/personas/ \
        --output_dir results/$METHOD/
done

echo "=== Done! ==="
