#!/bin/bash
#SBATCH --job-name=infer
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/infer_%j.out
#SBATCH --error=logs/infer_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
cd ~/ACL

echo "--- prompt_only $(date) ---"
mkdir -p results/prompt_only
python scripts/inference/run_all_inference.py \
    --method prompt_only \
    --dialogue_dir data/held_out_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir results/prompt_only/

echo "--- finetuned $(date) ---"
mkdir -p results/finetuned
python scripts/inference/run_all_inference.py \
    --method finetuned \
    --model_dir models/finetuned_baseline/ \
    --dialogue_dir data/held_out_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir results/finetuned/

echo "--- token_rl $(date) ---"
mkdir -p results/token_rl
python scripts/inference/run_all_inference.py \
    --method token_rl \
    --model_dir models/token_rl_baseline/ \
    --dialogue_dir data/held_out_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir results/token_rl/

echo "--- strategy_rl $(date) ---"
mkdir -p results/strategy_rl
python scripts/inference/run_all_inference.py \
    --method strategy_rl \
    --model_dir models/strategy_rl/ \
    --dialogue_dir data/held_out_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir results/strategy_rl/

echo "--- ablation_no_verifier $(date) ---"
mkdir -p results/ablation_no_verifier
python scripts/inference/run_all_inference.py \
    --method ablation_no_verifier \
    --model_dir models/strategy_rl/ \
    --dialogue_dir data/held_out_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir results/ablation_no_verifier/

echo "--- ablation_no_state $(date) ---"
mkdir -p results/ablation_no_state
python scripts/inference/run_all_inference.py \
    --method ablation_no_state \
    --model_dir models/strategy_rl/ \
    --dialogue_dir data/held_out_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir results/ablation_no_state/

echo "--- ablation_random $(date) ---"
mkdir -p results/ablation_random
python scripts/inference/run_all_inference.py \
    --method ablation_random \
    --model_dir models/strategy_rl/ \
    --dialogue_dir data/held_out_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir results/ablation_random/

echo "=== All Inference Done! ==="
