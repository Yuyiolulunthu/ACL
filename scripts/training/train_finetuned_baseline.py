"""
train_finetuned_baseline.py
Standard SFT baseline: LoRA fine-tuning Llama-3-8B to predict patient responses.
Input: persona + conversation history → predict next patient utterance

Usage:
    python train_finetuned_baseline.py \
        --dialogue_dir data/training_dialogues/ \
        --persona_dir data/personas/ \
        --output_dir models/finetuned_baseline/

SLURM: 1×H100, ~6 GPU-hours
"""

import argparse
import json
import os
import random
from pathlib import Path
import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import Dataset


class TherapyDialogueDataset(Dataset):
    """Format dialogues as: [persona] + history → next patient utterance."""
    def __init__(self, dialogues, persona_map, tokenizer, max_length=1024):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        for dialogue in dialogues:
            persona = persona_map.get(dialogue.get("persona_id"))
            if persona is None:
                continue

            beliefs = "; ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
            persona_str = (
                f"Patient: {persona['demographics']['name']}, {persona['demographics']['age']}yo, "
                f"{persona['demographics']['occupation']}. "
                f"Severity: {persona['clinical']['severity']}. "
                f"Core beliefs: {beliefs}."
            )

            turns = dialogue.get("turns", [])
            history = []

            for turn in turns:
                if turn["speaker"] == "therapist":
                    history.append(f"Therapist: {turn.get('utterance', '')}")
                elif turn["speaker"] == "patient":
                    # Create training sample: persona + history → patient response
                    prompt = persona_str + "\n\n" + "\n".join(history[-6:])  # last 6 turns
                    prompt += "\nPatient:"
                    target = " " + turn.get("utterance", "")
                    self.samples.append({"prompt": prompt, "target": target})
                    history.append(f"Patient: {turn['utterance']}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        full_text = sample["prompt"] + sample["target"] + self.tokenizer.eos_token

        encoding = self.tokenizer(
            full_text, max_length=self.max_length,
            truncation=True, padding="max_length",
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze()
        attention_mask = encoding["attention_mask"].squeeze()

        # Labels: mask the prompt portion (only train on target)
        prompt_len = len(self.tokenizer(sample["prompt"])["input_ids"])
        labels = input_ids.clone()
        labels[:prompt_len] = -100

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialogue_dir", type=str, default="data/training_dialogues/")
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--output_dir", type=str, default="models/finetuned_baseline/")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load data
    dialogues = [json.load(open(f)) for f in sorted(Path(args.dialogue_dir).glob("TD*.json"))]
    persona_map = {}
    for f in sorted(Path(args.persona_dir).glob("P*.json")):
        p = json.load(open(f))
        persona_map[p["persona_id"]] = p
    print(f"Loaded {len(dialogues)} dialogues, {len(persona_map)} personas")

    # Model + LoRA
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, token=os.environ.get("HF_TOKEN"))
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.float16,
        device_map="auto", token=os.environ.get("HF_TOKEN")
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Dataset
    dataset = TherapyDialogueDataset(dialogues, persona_map, tokenizer)
    print(f"Training samples: {len(dataset)}")

    # Split 90/10
    train_size = int(0.9 * len(dataset))
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, len(dataset) - train_size])

    # Training
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,
        logging_steps=50,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
