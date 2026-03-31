"""
train_pcs_classifier.py
Train RoBERTa-base binary classifier for Persona Consistency Score (PCS).
Input: [CLS] persona_summary [SEP] utterance [SEP] → consistent/inconsistent

Usage:
    python train_pcs_classifier.py \
        --data_dir data/pcs_annotations/ \
        --output_dir models/pcs_classifier/ \
        --epochs 5

SLURM:
    1×H100, ~4 GPU-hours
"""

import argparse
import json
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizer, RobertaForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW
from tqdm import tqdm


class PCSDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item["persona_summary"],
            item["utterance"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(item["label"], dtype=torch.long),
        }


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in tqdm(loader, desc="Training"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()

            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    report = classification_report(all_labels, all_preds, target_names=["inconsistent", "consistent"], output_dict=True)
    cm = confusion_matrix(all_labels, all_preds)

    return avg_loss, report, cm, all_preds, all_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/pcs_annotations/")
    parser.add_argument("--output_dir", type=str, default="models/pcs_classifier/")
    parser.add_argument("--model_name", type=str, default="roberta-base")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    splits = {}
    for split in ["train", "val", "test"]:
        path = os.path.join(args.data_dir, f"{split}.json")
        with open(path) as f:
            splits[split] = json.load(f)
        print(f"  {split}: {len(splits[split])} samples")

    # Tokenizer + model
    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)
    model = RobertaForSequenceClassification.from_pretrained(args.model_name, num_labels=2)
    model.to(device)

    # Datasets
    train_ds = PCSDataset(splits["train"], tokenizer, args.max_length)
    val_ds = PCSDataset(splits["val"], tokenizer, args.max_length)
    test_ds = PCSDataset(splits["test"], tokenizer, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, total_steps)

    # Training loop
    best_val_f1 = 0
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        print(f"\n=== Epoch {epoch+1}/{args.epochs} ===")
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_report, val_cm, _, _ = evaluate(model, val_loader, device)

        val_f1 = val_report["weighted avg"]["f1-score"]
        print(f"  Train loss: {train_loss:.4f}, acc: {train_acc:.4f}")
        print(f"  Val loss: {val_loss:.4f}, F1: {val_f1:.4f}")
        print(f"  Val confusion matrix:\n{val_cm}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  ✓ Saved best model (F1={val_f1:.4f})")

    # Final test evaluation
    print("\n=== Test Set Evaluation ===")
    model = RobertaForSequenceClassification.from_pretrained(args.output_dir).to(device)
    test_loss, test_report, test_cm, test_preds, test_labels = evaluate(model, test_loader, device)

    print(f"Test F1: {test_report['weighted avg']['f1-score']:.4f}")
    print(f"Test Accuracy: {test_report['accuracy']:.4f}")
    print(f"Confusion Matrix:\n{test_cm}")
    print(classification_report(test_labels, test_preds, target_names=["inconsistent", "consistent"]))

    # Save evaluation results
    eval_results = {
        "test_f1": test_report["weighted avg"]["f1-score"],
        "test_accuracy": test_report["accuracy"],
        "test_report": test_report,
        "confusion_matrix": test_cm.tolist(),
        "best_val_f1": best_val_f1,
        "args": vars(args),
    }
    with open(os.path.join(args.output_dir, "eval_results.json"), "w") as f:
        json.dump(eval_results, f, indent=2)

    print(f"\nModel saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
