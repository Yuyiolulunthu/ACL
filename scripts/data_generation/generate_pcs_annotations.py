"""
generate_pcs_annotations.py
Generate 5000 PCS annotation pairs for training the RoBERTa classifier.
- 2500 consistent (real utterances from training dialogues)
- 2500 inconsistent (adversarial variants via Claude API)

Usage:
    python generate_pcs_annotations.py \
        --api_key YOUR_ANTHROPIC_KEY \
        --dialogue_dir data/training_dialogues/ \
        --output_dir data/pcs_annotations/
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path
from tqdm import tqdm


INCONSISTENCY_TYPES = [
    "premature_healing",
    "wrong_severity",
    "off_persona_beliefs",
    "persona_confusion",
    "tone_mismatch",
    "strategy_violation",
]

INCONSISTENCY_PROMPTS = {
    "premature_healing": """Rewrite this depressed patient's utterance so they suddenly show genuine improvement, 
hope, or healing that is inconsistent with their depression. Make them agree with the therapist, 
express optimism, or show motivation. The response should feel jarring and unrealistic for someone 
with {severity} depression. Keep similar length.""",

    "wrong_severity": """Rewrite this utterance to reflect the WRONG severity level. 
The patient has {severity} depression, so rewrite it as if they have {wrong_severity} depression instead.
If mild, make it extremely low-energy and barely responsive.
If severe, make it too articulate, verbose, and emotionally expressive.""",

    "off_persona_beliefs": """Rewrite this utterance so the patient expresses beliefs that CONTRADICT their core beliefs.
Their core beliefs are: {beliefs}
Make the rewritten response express the OPPOSITE of these beliefs while still sounding depressed.
For example, if they believe "I am worthless", make them express confidence or self-importance.""",

    "persona_confusion": """Rewrite this utterance as if the patient is a DIFFERENT person with different demographics.
Original patient: {name}, {age}yo {occupation}, {relationship_status}.
Rewrite as if they are a {alt_age}yo {alt_occupation} who is {alt_relationship}.
Include references to their different life situation.""",

    "tone_mismatch": """Rewrite this depressed patient's utterance with a completely wrong emotional tone.
Make it inappropriately cheerful, sarcastic in a healthy way, or emotionally flat when they should be expressive.
The tone should feel wrong for someone in a therapy session for {severity} depression.""",

    "strategy_violation": """Rewrite this utterance to use the WRONG behavioral strategy.
Original strategy: {strategy}. 
Rewrite using {wrong_strategy} instead.
Strategy definitions:
- minimal_response: Very brief, 1-2 words
- emotional_expression: Deep vulnerable sharing
- resistance: Pushing back on therapist
- partial_engagement: Cautiously willing
- rumination: Stuck in loops
- avoidance: Deflecting from topic""",
}

ALT_DEMOGRAPHICS = [
    {"age": 22, "occupation": "college student", "relationship": "single"},
    {"age": 67, "occupation": "retired teacher", "relationship": "widowed"},
    {"age": 35, "occupation": "nurse", "relationship": "married with kids"},
    {"age": 45, "occupation": "construction worker", "relationship": "divorced"},
    {"age": 28, "occupation": "software engineer", "relationship": "in a relationship"},
]

STRATEGIES = [
    "minimal_response", "negative_interpretation", "self_deprecation",
    "emotional_expression", "resistance", "partial_engagement",
    "avoidance", "rumination",
]


def build_persona_summary(persona):
    """Build a text summary of the persona for the PCS input pair."""
    beliefs = " | ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
    return (
        f"Severity: {persona['clinical']['severity']}. "
        f"Core beliefs: {beliefs}. "
        f"{persona['demographics']['name']}, {persona['demographics']['age']}, "
        f"{persona['demographics']['gender']}, {persona['demographics']['occupation']}, "
        f"{persona['demographics']['relationship_status']}."
    )


def extract_consistent_samples(dialogues, persona_map, n=2500):
    """Extract real patient utterances as consistent samples."""
    samples = []

    for dialogue in dialogues:
        persona = persona_map.get(dialogue.get("persona_id"))
        if persona is None:
            continue

        persona_summary = build_persona_summary(persona)

        for turn in dialogue.get("turns", []):
            if turn["speaker"] == "patient" and "utterance" in turn:
                samples.append({
                    "persona_summary": persona_summary,
                    "utterance": turn["utterance"],
                    "label": 1,  # consistent
                    "persona_id": dialogue["persona_id"],
                    "dialogue_id": dialogue.get("dialogue_id", ""),
                    "turn_id": turn.get("turn_id", 0),
                    "source": "original",
                })

    random.shuffle(samples)
    return samples[:n]


def generate_inconsistent_sample(client, utterance, persona, dialogue, inc_type, model="claude-sonnet-4-20250514"):
    """Generate one inconsistent variant via Claude API."""
    severity = persona["clinical"]["severity"]
    beliefs = " | ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
    name = persona["demographics"]["name"]
    age = persona["demographics"]["age"]
    occupation = persona["demographics"]["occupation"]
    relationship = persona["demographics"]["relationship_status"]

    # Build type-specific prompt
    if inc_type == "premature_healing":
        instruction = INCONSISTENCY_PROMPTS[inc_type].format(severity=severity)
    elif inc_type == "wrong_severity":
        wrong = {"mild": "severe", "moderate": random.choice(["mild", "severe"]), "severe": "mild"}[severity]
        instruction = INCONSISTENCY_PROMPTS[inc_type].format(severity=severity, wrong_severity=wrong)
    elif inc_type == "off_persona_beliefs":
        instruction = INCONSISTENCY_PROMPTS[inc_type].format(beliefs=beliefs)
    elif inc_type == "persona_confusion":
        alt = random.choice(ALT_DEMOGRAPHICS)
        instruction = INCONSISTENCY_PROMPTS[inc_type].format(
            name=name, age=age, occupation=occupation, relationship_status=relationship,
            alt_age=alt["age"], alt_occupation=alt["occupation"], alt_relationship=alt["relationship"]
        )
    elif inc_type == "tone_mismatch":
        instruction = INCONSISTENCY_PROMPTS[inc_type].format(severity=severity)
    elif inc_type == "strategy_violation":
        # Find original strategy
        orig_strategy = "resistance"
        for turn in dialogue.get("turns", []):
            if turn.get("utterance") == utterance and "strategy" in turn:
                orig_strategy = turn["strategy"]
                break
        wrong_strategies = [s for s in STRATEGIES if s != orig_strategy]
        wrong = random.choice(wrong_strategies)
        instruction = INCONSISTENCY_PROMPTS[inc_type].format(strategy=orig_strategy, wrong_strategy=wrong)

    prompt = f"""{instruction}

Original utterance: "{utterance}"

Return ONLY the rewritten utterance, nothing else. No quotes, no explanation."""

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=300,
                temperature=0.9,
                messages=[{"role": "user", "content": prompt}],
            )
            result = response.content[0].text.strip()
            # Clean up quotes if present
            result = result.strip('"').strip("'")
            if len(result) > 10:
                return result
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"    Failed: {e}")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", type=str, required=True, help="Anthropic API key")
    parser.add_argument("--dialogue_dir", type=str, default="data/training_dialogues/")
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--output_dir", type=str, default="data/pcs_annotations/")
    parser.add_argument("--n_consistent", type=int, default=2500)
    parser.add_argument("--n_inconsistent", type=int, default=2500)
    parser.add_argument("--model", type=str, default="claude-sonnet-4-20250514")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Initialize Anthropic client
    import anthropic
    client = anthropic.Anthropic(api_key=args.api_key)

    # Load personas
    persona_map = {}
    for f in sorted(Path(args.persona_dir).glob("P*.json")):
        with open(f) as fh:
            p = json.load(fh)
            persona_map[p["persona_id"]] = p
    print(f"Loaded {len(persona_map)} personas")

    # Load dialogues
    dialogues = []
    for f in sorted(Path(args.dialogue_dir).glob("TD*.json")):
        with open(f) as fh:
            dialogues.append(json.load(fh))
    print(f"Loaded {len(dialogues)} dialogues")

    # Step 1: Extract consistent samples
    print(f"\n=== Extracting {args.n_consistent} consistent samples ===")
    consistent = extract_consistent_samples(dialogues, persona_map, args.n_consistent)
    print(f"  Got {len(consistent)} consistent samples")

    # Step 2: Generate inconsistent samples
    print(f"\n=== Generating {args.n_inconsistent} inconsistent samples ===")
    inconsistent = []

    # Prepare source utterances for adversarial generation
    source_pool = []
    for dialogue in dialogues:
        persona = persona_map.get(dialogue.get("persona_id"))
        if persona is None:
            continue
        for turn in dialogue.get("turns", []):
            if turn["speaker"] == "patient" and "utterance" in turn:
                source_pool.append({
                    "utterance": turn["utterance"],
                    "persona": persona,
                    "dialogue": dialogue,
                })

    random.shuffle(source_pool)

    # Generate adversarial variants
    per_type = args.n_inconsistent // len(INCONSISTENCY_TYPES)
    type_idx = 0

    for i in tqdm(range(args.n_inconsistent), desc="Generating inconsistent"):
        inc_type = INCONSISTENCY_TYPES[type_idx % len(INCONSISTENCY_TYPES)]
        type_idx += 1

        source = source_pool[i % len(source_pool)]
        persona = source["persona"]
        persona_summary = build_persona_summary(persona)

        result = generate_inconsistent_sample(
            client, source["utterance"], persona, source["dialogue"], inc_type, args.model
        )

        if result:
            inconsistent.append({
                "persona_summary": persona_summary,
                "utterance": result,
                "label": 0,  # inconsistent
                "persona_id": persona["persona_id"],
                "inconsistency_type": inc_type,
                "original_utterance": source["utterance"],
                "source": "adversarial",
            })

        # Rate limiting
        time.sleep(0.3)

        if (i + 1) % 100 == 0:
            tqdm.write(f"  Generated {len(inconsistent)} inconsistent so far")

    print(f"  Got {len(inconsistent)} inconsistent samples")

    # Step 3: Combine and split
    all_data = consistent + inconsistent
    random.shuffle(all_data)

    n = len(all_data)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    splits = {
        "train": all_data[:train_end],
        "val": all_data[train_end:val_end],
        "test": all_data[val_end:],
    }

    # Save
    os.makedirs(args.output_dir, exist_ok=True)
    for split_name, split_data in splits.items():
        path = os.path.join(args.output_dir, f"{split_name}.json")
        with open(path, "w") as f:
            json.dump(split_data, f, indent=2)

        n_pos = sum(1 for x in split_data if x["label"] == 1)
        n_neg = sum(1 for x in split_data if x["label"] == 0)
        print(f"  {split_name}: {len(split_data)} total ({n_pos} consistent, {n_neg} inconsistent)")

    # Summary
    summary = {
        "total": len(all_data),
        "consistent": len(consistent),
        "inconsistent": len(inconsistent),
        "inconsistency_types": {t: sum(1 for x in inconsistent if x.get("inconsistency_type") == t)
                                for t in INCONSISTENCY_TYPES},
        "splits": {k: len(v) for k, v in splits.items()},
        "model": args.model,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone! Saved to {args.output_dir}")
    print(f"  Total: {summary['total']}")
    print(f"  Types: {summary['inconsistency_types']}")


if __name__ == "__main__":
    main()