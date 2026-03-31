"""
train_token_rl_baseline.py
Token-level RL baseline using REINFORCE (no TRL dependency).
Uses PCS classifier as reward signal at sequence level.

Usage:
    python train_token_rl_baseline.py \
        --sft_model_dir models/finetuned_baseline/ \
        --pcs_model_dir models/pcs_classifier/ \
        --output_dir models/token_rl_baseline/
"""

import argparse
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from reward_model import RewardModel


def build_prompts_from_dialogues(dialogue_dir, persona_dir, n_prompts=5000):
    """Extract (prompt, persona_summary, severity) tuples from training dialogues."""
    persona_map = {}
    for f in sorted(Path(persona_dir).glob("P*.json")):
        p = json.load(open(f))
        persona_map[p["persona_id"]] = p

    prompts = []
    for f in sorted(Path(dialogue_dir).glob("TD*.json")):
        dialogue = json.load(open(f))
        persona = persona_map.get(dialogue.get("persona_id"))
        if persona is None:
            continue

        beliefs = "; ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
        persona_summary = f"Severity: {persona['clinical']['severity']}. Beliefs: {beliefs}."
        persona_str = (
            f"Patient: {persona['demographics']['name']}, {persona['demographics']['age']}yo, "
            f"{persona['demographics']['occupation']}. {persona_summary}"
        )

        turns = dialogue.get("turns", [])
        history = []
        for turn in turns:
            if turn["speaker"] == "therapist":
                history.append(f"Therapist: {turn.get('utterance', '')}")
            elif turn["speaker"] == "patient":
                prompt = persona_str + "\n\n" + "\n".join(history[-6:]) + "\nPatient:"
                prompts.append({
                    "prompt": prompt,
                    "persona_summary": persona_summary,
                    "severity": persona["clinical"]["severity"],
                    "reference": turn.get("utterance", ""),
                })
                history.append(f"Patient: {turn.get('utterance', '')}")

        if len(prompts) >= n_prompts:
            break

    return prompts[:n_prompts]


def generate_with_logprobs(model, tokenizer, prompt, max_new_tokens=128, temperature=0.9):
    """Generate tokens with no_grad, then recompute log probs for REINFORCE."""
    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    input_ids = inputs["input_ids"].to(model.device)

    # Step 1: Generate with no_grad
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids, max_new_tokens=max_new_tokens,
            temperature=temperature, do_sample=True, top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = outputs[0][input_ids.shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    if len(gen_ids) == 0:
        return text, []

    # Step 2: Recompute log probs WITH gradients
    full_ids = outputs[0].unsqueeze(0)
    logits = model(input_ids=full_ids).logits
    prompt_len = input_ids.shape[1]
    gen_logits = logits[0, prompt_len-1:-1, :] / temperature
    gen_log_probs = F.log_softmax(gen_logits, dim=-1)
    token_log_probs = gen_log_probs.gather(1, gen_ids.unsqueeze(1)).squeeze(1)

    return text, token_log_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_model_dir", type=str, default="models/finetuned_baseline/")
    parser.add_argument("--pcs_model_dir", type=str, default="models/pcs_classifier/")
    parser.add_argument("--dialogue_dir", type=str, default="data/training_dialogues/")
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--output_dir", type=str, default="models/token_rl_baseline/")
    parser.add_argument("--n_steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_coef", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load SFT model
    print("Loading SFT model...")
    tokenizer = AutoTokenizer.from_pretrained(args.sft_model_dir)
    tokenizer.pad_token = tokenizer.eos_token

    # Load base model + LoRA
    base_model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name, torch_dtype=torch.float16,
        device_map="auto", token=os.environ.get("HF_TOKEN")
    )

    # Try loading existing LoRA weights
    try:
        model = PeftModel.from_pretrained(model, args.sft_model_dir)
        print("Loaded LoRA from SFT")
    except Exception as e:
        print(f"Could not load LoRA ({e}), adding new LoRA")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16, lora_alpha=32, lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_config)

    model.train()
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True


    # Reward model
    print("Loading reward model...")
    reward_fn = RewardModel(args.pcs_model_dir, device=str(device))

    # Build prompts
    print("Building prompts...")
    all_prompts = build_prompts_from_dialogues(args.dialogue_dir, args.persona_dir, args.n_steps * args.batch_size)
    print(f"Built {len(all_prompts)} prompts")

    # Optimizer (only LoRA params)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=args.lr)

    os.makedirs(args.output_dir, exist_ok=True)
    best_avg_reward = -float("inf")
    reward_history = []

    # Training loop
    for step in tqdm(range(args.n_steps), desc="Token-RL"):
        batch_idx = step * args.batch_size
        if batch_idx + args.batch_size > len(all_prompts):
            random.shuffle(all_prompts)
            batch_idx = 0

        batch = all_prompts[batch_idx:batch_idx + args.batch_size]
        batch_loss = 0
        batch_reward = 0

        for sample in batch:
            # Generate with current policy
            text, log_probs_list = generate_with_logprobs(model, tokenizer, sample["prompt"])

            if isinstance(log_probs_list, list) and not log_probs_list:
                continue

            # Compute reward
            r_consistency = reward_fn.compute_consistency(sample["persona_summary"], text)
            reward = r_consistency

            # Compute KL penalty against reference
            # Simplified: just use reward - kl_coef * mean_logprob as REINFORCE signal
            log_probs_tensor = log_probs_list  # already a tensor
            adjusted_reward = reward - args.kl_coef * log_probs_tensor.mean().item()

            # REINFORCE loss: -reward * sum(log_probs)
            loss = -adjusted_reward * log_probs_tensor.sum()
            batch_loss += loss
            batch_reward += reward

        if batch_loss != 0:
            avg_loss = batch_loss / args.batch_size
            avg_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad()

        avg_reward = batch_reward / args.batch_size
        reward_history.append(avg_reward)

        if (step + 1) % 50 == 0:
            recent_avg = np.mean(reward_history[-50:])
            tqdm.write(f"  Step {step+1}: avg_reward={recent_avg:.4f}")

            if recent_avg > best_avg_reward:
                best_avg_reward = recent_avg
                model.save_pretrained(args.output_dir)
                tokenizer.save_pretrained(args.output_dir)
                tqdm.write(f"  ✓ Saved best (reward={recent_avg:.4f})")

    # Save final
    model.save_pretrained(os.path.join(args.output_dir, "final"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "final"))

    summary = {
        "best_avg_reward": best_avg_reward,
        "n_steps": args.n_steps,
        "reward_history_sample": reward_history[::50],
    }
    with open(os.path.join(args.output_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Done! Best avg reward: {best_avg_reward:.4f}")
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()