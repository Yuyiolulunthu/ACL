#!/bin/bash
#SBATCH --job-name=ablation_claude
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/ablation_claude_%j.out
#SBATCH --error=logs/ablation_claude_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
cd ~/ACL

export ANTHROPIC_API_KEY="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"

python scripts/inference/run_all_inference.py \
  --method ablation_no_verifier \
  --generator claude \
  --model_dir models/strategy_rl/ \
  --dialogue_dir data/held_out_dialogues/ \
  --persona_dir data/personas/ \
  --output_dir inference/results/ablation_no_verifier_claude/

python scripts/inference/run_all_inference.py \
  --method ablation_no_state \
  --generator claude \
  --model_dir models/strategy_rl/ \
  --dialogue_dir data/held_out_dialogues/ \
  --persona_dir data/personas/ \
  --output_dir inference/results/ablation_no_state_claude/


python scripts/inference/run_all_inference.py \
  --method ablation_random \
  --generator claude \
  --model_dir models/strategy_rl/ \
  --dialogue_dir data/held_out_dialogues/ \
  --persona_dir data/personas/ \
  --output_dir inference/results/ablation_random_claude/
echo "=== Done! ==="