#!/bin/bash
# ============================================================
# SLURM Job Scripts for ACL 2026 Revision
# Account: acd115010, Partition: normal, Cluster: NCHC Nano5
#
# Usage: Copy each section into its own .sh file, or use as-is
#        with the provided Makefile targets.
# ============================================================

# ==== 1. train_pcs_classifier.sh ====
cat > scripts/slurm/train_pcs_classifier.sh << 'SLURM_EOF'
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

echo "=== PCS Classifier Training ==="
echo "Job: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Start: $(date)"

python scripts/training/train_pcs_classifier.py \
    --data_dir data/pcs_annotations/ \
    --output_dir models/pcs_classifier/ \
    --epochs 5 --batch_size 32 --lr 2e-5

echo "End: $(date)"
SLURM_EOF

# ==== 2. train_strategy_rl_sft.sh ====
cat > scripts/slurm/train_strategy_rl_sft.sh << 'SLURM_EOF'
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

echo "=== Strategy RL - SFT Phase ==="
echo "Start: $(date)"

python scripts/training/train_strategy_rl.py --mode sft \
    --dialogue_dir data/training_dialogues/ \
    --output_dir models/strategy_rl/ \
    --sft_epochs 20 --batch_size 64 --lr 3e-5

echo "End: $(date)"
SLURM_EOF

# ==== 3. train_strategy_rl_ppo.sh ====
cat > scripts/slurm/train_strategy_rl_ppo.sh << 'SLURM_EOF'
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

echo "=== Strategy RL - PPO Phase ==="
echo "Start: $(date)"

python scripts/training/train_strategy_rl.py --mode ppo \
    --dialogue_dir data/training_dialogues/ \
    --persona_dir data/personas/ \
    --pcs_model_dir models/pcs_classifier/ \
    --pretrained models/strategy_rl/sft_policy.pt \
    --output_dir models/strategy_rl/ \
    --n_episodes 10000 --batch_size 64

echo "End: $(date)"
SLURM_EOF

# ==== 4. train_finetuned.sh ====
cat > scripts/slurm/train_finetuned.sh << 'SLURM_EOF'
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
export HF_TOKEN="YOUR_HF_TOKEN"
cd ~/ACL

echo "=== Fine-tuned Baseline Training ==="
echo "Start: $(date)"

pip install peft --quiet

python scripts/training/train_finetuned_baseline.py \
    --dialogue_dir data/training_dialogues/ \
    --persona_dir data/personas/ \
    --output_dir models/finetuned_baseline/ \
    --epochs 3

echo "End: $(date)"
SLURM_EOF

# ==== 5. train_token_rl.sh ====
cat > scripts/slurm/train_token_rl.sh << 'SLURM_EOF'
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
export HF_TOKEN="YOUR_HF_TOKEN"
cd ~/ACL

echo "=== Token-level RL Baseline ==="
echo "Start: $(date)"

pip install trl --quiet

python scripts/training/train_token_rl_baseline.py \
    --sft_model_dir models/finetuned_baseline/ \
    --pcs_model_dir models/pcs_classifier/ \
    --output_dir models/token_rl_baseline/

echo "End: $(date)"
SLURM_EOF

# ==== 6. run_inference_all.sh ====
cat > scripts/slurm/run_inference_all.sh << 'SLURM_EOF'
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
export HF_TOKEN="YOUR_HF_TOKEN"
cd ~/ACL

echo "=== Running ALL inference ==="
echo "Start: $(date)"

for METHOD in prompt_only finetuned token_rl strategy_rl ablation_no_verifier ablation_no_state ablation_random; do
    echo "--- $METHOD ---"
    mkdir -p results/$METHOD

    if [ "$METHOD" = "finetuned" ]; then
        MODEL_DIR="models/finetuned_baseline/"
    elif [ "$METHOD" = "token_rl" ]; then
        MODEL_DIR="models/token_rl_baseline/"
    else
        MODEL_DIR="models/strategy_rl/"
    fi

    python scripts/inference/run_all_inference.py \
        --method $METHOD \
        --model_dir $MODEL_DIR \
        --dialogue_dir cot_experiment/data/held_out_dialogues/ \
        --persona_dir data/personas/ \
        --output_dir results/$METHOD/

    echo "$METHOD done: $(date)"
done

echo "=== All inference done! ==="
echo "End: $(date)"
SLURM_EOF

# ==== 7. run_evaluation.sh ====
cat > scripts/slurm/run_evaluation.sh << 'SLURM_EOF'
#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --account=acd115010
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate patient_agent
cd ~/ACL

echo "=== Unified Evaluation ==="
echo "Start: $(date)"

python scripts/evaluation/evaluate_unified.py \
    --results_dirs results/prompt_only results/finetuned results/token_rl \
                   results/cot_baseline results/strategy_rl \
                   results/ablation_no_verifier results/ablation_no_state results/ablation_random \
    --persona_dir data/personas/ \
    --pcs_model_dir models/pcs_classifier/ \
    --output_dir results/evaluation/

echo "--- Generating Figures ---"
python scripts/evaluation/generate_figures.py \
    --eval_dir results/evaluation/ \
    --output_dir figures/

echo "End: $(date)"
SLURM_EOF

echo "All SLURM scripts created in scripts/slurm/"
