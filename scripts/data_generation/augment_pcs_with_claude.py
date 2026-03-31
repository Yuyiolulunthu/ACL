"""
augment_pcs_with_claude.py
Add Claude-generated patient responses (label=1) to PCS annotation training data.
Fixes distribution shift between Llama-generated training data and Claude inference outputs.

Usage:
    python augment_pcs_with_claude.py \
        --claude_results_dir inference/results/strategy_rl_claude/ \
        --persona_dir data/personas/ \
        --annotations_dir data/pcs_annotations/ \
        --output_dir data/pcs_annotations_augmented/
"""

import argparse
import json
import os
import random
from pathlib import Path


def build_persona_summary(persona):
    beliefs = " | ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
    return (
        f"Severity: {persona['clinical']['severity']}. "
        f"Core beliefs: {beliefs}. "
        f"{persona['demographics']['name']}, {persona['demographics']['age']}, "
        f"{persona['demographics']['gender']}, {persona['demographics']['occupation']}, "
        f"{persona['demographics']['relationship_status']}."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--claude_results_dir", type=str, default="inference/results/strategy_rl_claude/")
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--annotations_dir", type=str, default="data/pcs_annotations/")
    parser.add_argument("--output_dir", type=str, default="data/pcs_annotations_augmented/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Load personas
    persona_map = {}
    for f in sorted(Path(args.persona_dir).glob("P*.json")):
        p = json.load(open(f))
        persona_map[p["persona_id"]] = p
    print(f"Loaded {len(persona_map)} personas")

    # Extract Claude-generated responses → label=1
    new_samples = []
    result_files = sorted(Path(args.claude_results_dir).glob("D*.json"))

    for f in result_files:
        result = json.load(open(f))
        persona = persona_map.get(result.get("persona_id"))
        if persona is None:
            continue

        persona_summary = build_persona_summary(persona)

        for turn in result.get("turns", []):
            response = turn.get("patient_response", "").strip()
            if not response or response == "[API ERROR]":
                continue

            new_samples.append({
                "persona_summary": persona_summary,
                "utterance": response,
                "label": 1,  # consistent — Claude followed the persona + strategy prompt
                "persona_id": result["persona_id"],
                "dialogue_id": result["dialogue_id"],
                "turn_id": turn["turn_id"],
                "source": "claude_strategy_rl",
                "strategy": turn.get("strategy_selected", ""),
            })

    print(f"Extracted {len(new_samples)} Claude-generated samples")

    # Load original splits
    os.makedirs(args.output_dir, exist_ok=True)
    random.shuffle(new_samples)

    # Split new samples 80/10/10 to match original ratio
    n = len(new_samples)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)
    new_train = new_samples[:train_end]
    new_val = new_samples[train_end:val_end]
    new_test = new_samples[val_end:]

    for split in ["train", "val", "test"]:
        orig = json.load(open(os.path.join(args.annotations_dir, f"{split}.json")))

        if split == "train":
            augmented = orig + new_train
        elif split == "val":
            augmented = orig + new_val
        else:
            augmented = orig + new_test

        random.shuffle(augmented)

        out_path = os.path.join(args.output_dir, f"{split}.json")
        json.dump(augmented, open(out_path, "w"), indent=2)

        n_pos = sum(1 for x in augmented if x["label"] == 1)
        n_neg = sum(1 for x in augmented if x["label"] == 0)
        n_claude = sum(1 for x in augmented if x.get("source") == "claude_strategy_rl")
        print(f"  {split}: {len(augmented)} total ({n_pos} consistent, {n_neg} inconsistent, {n_claude} claude)")

    # Save summary
    summary = {
        "original_annotations_dir": args.annotations_dir,
        "claude_results_dir": args.claude_results_dir,
        "new_claude_samples": len(new_samples),
        "split": {"train": len(new_train), "val": len(new_val), "test": len(new_test)},
    }
    json.dump(summary, open(os.path.join(args.output_dir, "summary.json"), "w"), indent=2)
    print(f"\nAugmented data saved to {args.output_dir}")


if __name__ == "__main__":
    main()