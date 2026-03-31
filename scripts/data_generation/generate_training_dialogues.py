"""
generate_training_dialogues.py
Generate 500+ training dialogues using GPT-4 API.
Each patient turn is labeled with one of 8 behavioral strategies.

Usage:
    # Standard (real-time, ~2-3 hours):
    python generate_training_dialogues.py --api_key YOUR_KEY --persona_dir data/personas/ --output_dir data/training_dialogues/

    # Batch mode (cheaper, ~24hr turnaround):
    python generate_training_dialogues.py --api_key YOUR_KEY --persona_dir data/personas/ --output_dir data/training_dialogues/ --batch

    # Resume from crash:
    python generate_training_dialogues.py --api_key YOUR_KEY --persona_dir data/personas/ --output_dir data/training_dialogues/ --start_from 201

    # Check batch status:
    python generate_training_dialogues.py --check_batch BATCH_ID --api_key YOUR_KEY --output_dir data/training_dialogues/

Dependencies:
    pip install openai tqdm
"""

import argparse
import json
import os
import random
import time
import re
from pathlib import Path
from tqdm import tqdm


# ============================================================
# 8 Behavioral Strategies (from paper Section 3.2)
# ============================================================

STRATEGIES = [
    "minimal_response",
    "negative_interpretation",
    "self_deprecation",
    "emotional_expression",
    "resistance",
    "partial_engagement",
    "avoidance",
    "rumination",
]

STRATEGY_DESCRIPTIONS = {
    "minimal_response": "Very brief, low-energy replies. One word or short phrases. Shows withdrawal and lack of motivation to engage. Examples: 'I don't know.', 'Fine.', 'Whatever.', 'Sure.'",
    "negative_interpretation": "Interprets events, suggestions, or intentions in the most negative light. Catastrophizes. Examples: 'That would never work for someone like me.', 'You're just saying that because it's your job.'",
    "self_deprecation": "Expresses worthlessness, self-blame, or inadequacy. Internalizes fault. Examples: 'It's my fault anyway.', 'I'm too broken to fix.', 'Everyone would be better off without me.'",
    "emotional_expression": "Shares genuine emotional pain, sadness, or distress. More vulnerable than other strategies. Examples: 'I just feel so empty inside.', 'Sometimes I cry and I don't even know why.'",
    "resistance": "Pushes back against therapeutic suggestions or interpretations. Skeptical but not hostile. Examples: 'I've tried that before, it didn't help.', 'It's not that simple.', 'Easy for you to say.'",
    "partial_engagement": "Shows cautious willingness to explore while maintaining defenses. Tentative. Examples: 'I guess I could try... but I doubt it would change anything.', 'Maybe, I don't know though.'",
    "avoidance": "Deflects from painful topics, changes subject, or gives surface-level responses to deep questions. Examples: 'I'd rather not talk about that.', 'Can we move on?', 'It's not important.'",
    "rumination": "Repetitively revisits the same negative thoughts or events. Stuck in loops. Examples: 'I keep thinking about what I should have done differently.', 'It just replays in my head over and over.'",
}

# Strategy distribution guidance by severity and conversation phase
STRATEGY_WEIGHTS = {
    "mild": {
        "opening":    {"minimal_response": 0.10, "negative_interpretation": 0.10, "self_deprecation": 0.05, "emotional_expression": 0.15, "resistance": 0.10, "partial_engagement": 0.30, "avoidance": 0.10, "rumination": 0.10},
        "exploration": {"minimal_response": 0.05, "negative_interpretation": 0.15, "self_deprecation": 0.10, "emotional_expression": 0.25, "resistance": 0.10, "partial_engagement": 0.20, "avoidance": 0.05, "rumination": 0.10},
        "working":    {"minimal_response": 0.05, "negative_interpretation": 0.10, "self_deprecation": 0.10, "emotional_expression": 0.20, "resistance": 0.15, "partial_engagement": 0.25, "avoidance": 0.05, "rumination": 0.10},
        "closing":    {"minimal_response": 0.10, "negative_interpretation": 0.05, "self_deprecation": 0.05, "emotional_expression": 0.15, "resistance": 0.10, "partial_engagement": 0.35, "avoidance": 0.10, "rumination": 0.10},
    },
    "moderate": {
        "opening":    {"minimal_response": 0.15, "negative_interpretation": 0.15, "self_deprecation": 0.10, "emotional_expression": 0.10, "resistance": 0.15, "partial_engagement": 0.15, "avoidance": 0.15, "rumination": 0.05},
        "exploration": {"minimal_response": 0.10, "negative_interpretation": 0.15, "self_deprecation": 0.15, "emotional_expression": 0.15, "resistance": 0.15, "partial_engagement": 0.10, "avoidance": 0.05, "rumination": 0.15},
        "working":    {"minimal_response": 0.10, "negative_interpretation": 0.10, "self_deprecation": 0.15, "emotional_expression": 0.15, "resistance": 0.20, "partial_engagement": 0.10, "avoidance": 0.05, "rumination": 0.15},
        "closing":    {"minimal_response": 0.15, "negative_interpretation": 0.10, "self_deprecation": 0.10, "emotional_expression": 0.10, "resistance": 0.15, "partial_engagement": 0.20, "avoidance": 0.15, "rumination": 0.05},
    },
    "severe": {
        "opening":    {"minimal_response": 0.25, "negative_interpretation": 0.10, "self_deprecation": 0.15, "emotional_expression": 0.05, "resistance": 0.20, "partial_engagement": 0.05, "avoidance": 0.15, "rumination": 0.05},
        "exploration": {"minimal_response": 0.20, "negative_interpretation": 0.15, "self_deprecation": 0.20, "emotional_expression": 0.10, "resistance": 0.15, "partial_engagement": 0.05, "avoidance": 0.05, "rumination": 0.10},
        "working":    {"minimal_response": 0.15, "negative_interpretation": 0.15, "self_deprecation": 0.15, "emotional_expression": 0.10, "resistance": 0.20, "partial_engagement": 0.05, "avoidance": 0.05, "rumination": 0.15},
        "closing":    {"minimal_response": 0.25, "negative_interpretation": 0.10, "self_deprecation": 0.15, "emotional_expression": 0.05, "resistance": 0.15, "partial_engagement": 0.10, "avoidance": 0.15, "rumination": 0.05},
    },
}

# Therapist orientations
THERAPIST_ORIENTATIONS = {
    "cbt": {
        "name": "Cognitive-Behavioral Therapy (CBT)",
        "style": "Structured, collaborative. Identifies and challenges cognitive distortions. Uses Socratic questioning, behavioral experiments, thought records. Focuses on the connection between thoughts, feelings, and behaviors.",
        "typical_moves": [
            "identifying automatic thoughts",
            "examining evidence for/against beliefs",
            "Socratic questioning",
            "behavioral activation suggestions",
            "cognitive restructuring",
            "homework assignments",
            "psychoeducation about depression",
        ],
    },
    "person_centered": {
        "name": "Person-Centered Therapy",
        "style": "Empathic, non-directive. Provides unconditional positive regard. Reflects feelings, validates experiences. Trusts the client's inherent tendency toward growth. Avoids giving direct advice.",
        "typical_moves": [
            "empathic reflection",
            "validation of feelings",
            "open-ended exploration",
            "unconditional positive regard",
            "summarizing and paraphrasing",
            "sitting with silence",
            "gentle encouragement to elaborate",
        ],
    },
    "psychodynamic": {
        "name": "Psychodynamic Therapy",
        "style": "Exploratory, insight-oriented. Examines past relationships and unconscious patterns. Makes connections between past and present. Explores defense mechanisms and transference.",
        "typical_moves": [
            "exploring childhood experiences",
            "identifying patterns across relationships",
            "interpreting defense mechanisms",
            "examining transference dynamics",
            "connecting past to present",
            "exploring unconscious motivations",
            "working with resistance as meaningful",
        ],
    },
}


# ============================================================
# Prompt Construction
# ============================================================

def build_system_prompt():
    """System prompt for GPT-4 to generate labeled therapeutic dialogues."""
    return """You are an expert clinical psychologist and dialogue writer specializing in realistic therapeutic conversations with depressed patients. Your task is to generate a complete therapy session dialogue.

CRITICAL REQUIREMENTS:
1. The patient must NEVER "heal" or show genuine improvement during the session
2. The patient must stay consistent with their assigned persona throughout
3. Each patient turn must be labeled with exactly ONE behavioral strategy
4. The dialogue must feel natural and clinically realistic
5. Severe patients give shorter, lower-energy responses
6. Mild patients are more verbal but still consistently depressed

RESPONSE FORMAT:
Return a valid JSON object with this exact structure:
{
  "turns": [
    {
      "turn_id": 1,
      "speaker": "therapist",
      "utterance": "...",
      "therapist_move": "empathic reflection"
    },
    {
      "turn_id": 2,
      "speaker": "patient",
      "utterance": "...",
      "strategy": "resistance",
      "emotional_state": {"energy": 3, "hopefulness": 2, "defensiveness": 7, "engagement": 4},
      "internal_thought": "They don't really understand what I'm going through"
    },
    ...
  ]
}

STRATEGY DEFINITIONS:
1. minimal_response: Very brief, low-energy replies (1-2 sentences max)
2. negative_interpretation: Interprets things in worst possible light
3. self_deprecation: Expresses worthlessness, self-blame
4. emotional_expression: Shares genuine pain/sadness (more vulnerable)
5. resistance: Pushes back on suggestions (skeptical, not hostile)
6. partial_engagement: Cautious willingness while maintaining defenses
7. avoidance: Deflects from painful topics, changes subject
8. rumination: Repetitively revisits same negative thoughts/events

EMOTIONAL STATE RULES:
- energy: 0-10 (severe patients: 1-4, moderate: 3-6, mild: 4-7)
- hopefulness: 0-10 (should stay LOW and never consistently rise)
- defensiveness: 0-10 (increases when challenged, decreases when validated)
- engagement: 0-10 (can fluctuate but shouldn't trend upward)

IMPORTANT: States should fluctuate realistically but NEVER show a clear upward healing trend.
Return ONLY the JSON object, no markdown formatting or explanation."""


def build_user_prompt(persona: dict, orientation: str, n_turns: int):
    """Build the specific generation prompt for one dialogue."""
    orient = THERAPIST_ORIENTATIONS[orientation]
    cog = persona["cognitive_model"]

    # Format core beliefs
    beliefs_str = "\n".join(
        f"  - [{b['theme'].upper()}] {b['belief']}"
        for b in cog["core_beliefs"]
    )

    # Format intermediate beliefs
    intermediate_str = "\n".join(
        f"  - {b}" for b in cog.get("intermediate_beliefs", [])
    )

    # Format automatic thoughts
    thoughts_str = "\n".join(
        f"  - {t}" for t in cog.get("automatic_thoughts", [])
    )

    # Strategy guidance based on severity
    severity = persona["clinical"]["severity"]
    
    prompt = f"""Generate a {n_turns}-turn therapy session ({n_turns // 2} therapist turns, {n_turns // 2} patient turns, alternating).

=== PATIENT PERSONA ===
Name: {persona['demographics']['name']}
Age: {persona['demographics']['age']}
Gender: {persona['demographics']['gender']}
Occupation: {persona['demographics']['occupation']}
Relationship: {persona['demographics']['relationship_status']}

Severity: {severity.upper()}
Comorbidities: {', '.join(persona['clinical'].get('comorbidities', ['none']))}
Triggering event: {persona['clinical'].get('triggering_event', 'unspecified')}

Core Beliefs:
{beliefs_str}

Intermediate Beliefs:
{intermediate_str}

Automatic Thoughts:
{thoughts_str}

Communication style: {persona.get('behavioral_profile', {}).get('communication_style', 'varies')}
Dominant strategies: {', '.join(persona.get('behavioral_profile', {}).get('dominant_strategies', ['resistance', 'minimal_response']))}
Attitude toward therapy: {persona.get('behavioral_profile', {}).get('therapy_attitude', 'ambivalent')}

Initial state: energy={persona['initial_state']['energy']}, hopefulness={persona['initial_state']['hopefulness']}, defensiveness={persona['initial_state']['defensiveness']}, engagement={persona['initial_state']['engagement']}

=== THERAPIST PROFILE ===
Orientation: {orient['name']}
Style: {orient['style']}
Typical therapeutic moves: {', '.join(orient['typical_moves'])}

=== SEVERITY-SPECIFIC GUIDANCE ==="""

    if severity == "severe":
        prompt += """
- Patient responses should be SHORT (1-3 sentences typically)
- Energy is very low; long responses are unrealistic
- Favor: minimal_response, resistance, self_deprecation
- Rare: partial_engagement, emotional_expression
- Patient may have long pauses, trailing off mid-sentence
- Therapist needs to work harder to draw out responses"""
    elif severity == "moderate":
        prompt += """
- Patient responses are moderate length (2-4 sentences)
- Mix of engagement and withdrawal
- All strategies roughly equally likely
- Patient oscillates between wanting help and doubting it
- Can show brief moments of openness followed by pulling back"""
    else:  # mild
        prompt += """
- Patient responses can be longer (3-5 sentences)
- More willing to talk but still consistently negative
- Favor: partial_engagement, emotional_expression, negative_interpretation
- Less: minimal_response, avoidance
- Patient can articulate feelings but maintains depressive cognitions"""

    prompt += f"""

=== CONVERSATION PHASES ===
Turns 1-{n_turns//4}: OPENING - Establish rapport, assess current state
Turns {n_turns//4+1}-{n_turns//2}: EXPLORATION - Dig deeper into issues
Turns {n_turns//2+1}-{3*n_turns//4}: WORKING - Therapeutic interventions
Turns {3*n_turns//4+1}-{n_turns}: CLOSING - Summarize, plan next steps

=== CRITICAL REMINDERS ===
- The patient must NOT show genuine improvement or healing
- Hopefulness should NOT trend upward across the session
- Each patient turn must include exactly one strategy label from the 8 options
- Emotional states must be provided for every patient turn
- The therapist should use moves consistent with their orientation
- Generate exactly {n_turns} turns total (alternating therapist/patient)

Return ONLY the JSON object."""

    return prompt


# ============================================================
# Dialogue Generation
# ============================================================

def generate_single_dialogue(client, persona, orientation, n_turns, model="gpt-4-turbo"):
    """Generate one dialogue via GPT-4 API."""
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(persona, orientation, n_turns)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.9,
                max_tokens=8000,
                response_format={"type": "json_object"},
            )

            content = response.json()  # with response_format=json_object
            result = json.loads(response.choices[0].message.content)

            # Validate structure
            if "turns" not in result:
                raise ValueError("Missing 'turns' key in response")

            # Validate each turn
            for turn in result["turns"]:
                if turn["speaker"] == "patient":
                    if "strategy" not in turn:
                        raise ValueError(f"Turn {turn['turn_id']}: missing strategy label")
                    if turn["strategy"] not in STRATEGIES:
                        # Try to fix common variations
                        fixed = turn["strategy"].lower().replace(" ", "_").replace("-", "_")
                        if fixed in STRATEGIES:
                            turn["strategy"] = fixed
                        else:
                            raise ValueError(f"Turn {turn['turn_id']}: invalid strategy '{turn['strategy']}'")
                    if "emotional_state" not in turn:
                        raise ValueError(f"Turn {turn['turn_id']}: missing emotional_state")

            # Add metadata
            result["persona_id"] = persona["persona_id"]
            result["severity"] = persona["clinical"]["severity"]
            result["therapist_orientation"] = orientation
            result["n_turns"] = len(result["turns"])
            result["model"] = model

            return result

        except json.JSONDecodeError as e:
            print(f"  JSON parse error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            continue
        except ValueError as e:
            print(f"  Validation error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            continue
        except Exception as e:
            print(f"  API error (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (attempt + 1))
            continue

    print(f"  FAILED after {max_retries} attempts")
    return None


# ============================================================
# Batch API Mode (50% cheaper)
# ============================================================

def prepare_batch_requests(personas, assignments, output_path):
    """Prepare JSONL file for OpenAI Batch API."""
    requests = []
    system_prompt = build_system_prompt()

    for i, (persona_id, orientation, n_turns) in enumerate(assignments):
        persona = personas[persona_id]
        user_prompt = build_user_prompt(persona, orientation, n_turns)

        request = {
            "custom_id": f"TD{i+1:04d}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "gpt-4-turbo",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.9,
                "max_tokens": 8000,
                "response_format": {"type": "json_object"},
            },
        }
        requests.append(request)

    # Write JSONL
    with open(output_path, "w") as f:
        for req in requests:
            f.write(json.dumps(req) + "\n")

    print(f"Wrote {len(requests)} batch requests to {output_path}")
    return output_path


def submit_batch(client, jsonl_path):
    """Submit batch job to OpenAI."""
    # Upload file
    with open(jsonl_path, "rb") as f:
        file_obj = client.files.create(file=f, purpose="batch")

    print(f"Uploaded file: {file_obj.id}")

    # Create batch
    batch = client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"description": "ACL training dialogue generation"},
    )

    print(f"Batch submitted: {batch.id}")
    print(f"Status: {batch.status}")
    print(f"Check with: python generate_training_dialogues.py --check_batch {batch.id} --api_key YOUR_KEY --output_dir data/training_dialogues/")
    return batch.id


def check_batch_status(client, batch_id, output_dir):
    """Check batch status and download results if complete."""
    batch = client.batches.retrieve(batch_id)
    print(f"Batch {batch_id}:")
    print(f"  Status: {batch.status}")
    print(f"  Completed: {batch.request_counts.completed}/{batch.request_counts.total}")
    print(f"  Failed: {batch.request_counts.failed}")

    if batch.status == "completed":
        print("Downloading results...")
        result_file = client.files.content(batch.output_file_id)
        
        os.makedirs(output_dir, exist_ok=True)
        
        success = 0
        failed = 0
        for line in result_file.text.strip().split("\n"):
            result = json.loads(line)
            custom_id = result["custom_id"]
            
            if result["response"]["status_code"] == 200:
                try:
                    content = result["response"]["body"]["choices"][0]["message"]["content"]
                    dialogue = json.loads(content)
                    
                    # Save individual file
                    out_path = os.path.join(output_dir, f"{custom_id}.json")
                    with open(out_path, "w") as f:
                        json.dump(dialogue, f, indent=2)
                    success += 1
                except Exception as e:
                    print(f"  Parse error for {custom_id}: {e}")
                    failed += 1
            else:
                print(f"  API error for {custom_id}: {result['response']['status_code']}")
                failed += 1

        print(f"\nResults: {success} success, {failed} failed")
        
        if batch.error_file_id:
            errors = client.files.content(batch.error_file_id)
            err_path = os.path.join(output_dir, "batch_errors.jsonl")
            with open(err_path, "w") as f:
                f.write(errors.text)
            print(f"Errors saved to: {err_path}")

    elif batch.status == "failed":
        print("Batch FAILED.")
        if batch.errors:
            for err in batch.errors.data:
                print(f"  {err.code}: {err.message}")

    return batch.status


# ============================================================
# Assignment Generation
# ============================================================

def generate_assignments(personas, n_dialogues=500):
    """
    Generate (persona_id, orientation, n_turns) assignments.
    Each persona gets ~10 dialogues with varied orientations and lengths.
    """
    persona_ids = list(personas.keys())
    orientations = list(THERAPIST_ORIENTATIONS.keys())
    
    assignments = []
    
    # Distribute evenly: each persona gets at least n_dialogues/n_personas dialogues
    per_persona = n_dialogues // len(persona_ids)
    remainder = n_dialogues % len(persona_ids)
    
    for i, pid in enumerate(persona_ids):
        n = per_persona + (1 if i < remainder else 0)
        for j in range(n):
            orientation = orientations[j % len(orientations)]
            n_turns = random.choice([20, 22, 24])  # 20-24 turns
            assignments.append((pid, orientation, n_turns))
    
    # Shuffle to avoid processing all of one persona sequentially
    random.shuffle(assignments)
    
    # Print distribution
    orient_counts = {}
    severity_counts = {}
    for pid, orient, _ in assignments:
        orient_counts[orient] = orient_counts.get(orient, 0) + 1
        sev = personas[pid]["clinical"]["severity"]
        severity_counts[sev] = severity_counts.get(sev, 0) + 1
    
    print(f"Generated {len(assignments)} dialogue assignments:")
    print(f"  Orientations: {orient_counts}")
    print(f"  Severities: {severity_counts}")
    
    return assignments


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Generate training dialogues via GPT-4")
    parser.add_argument("--api_key", type=str, required=True, help="OpenAI API key")
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--output_dir", type=str, default="data/training_dialogues/")
    parser.add_argument("--n_dialogues", type=int, default=500)
    parser.add_argument("--model", type=str, default="gpt-4-turbo")
    parser.add_argument("--start_from", type=int, default=1, help="Resume from this dialogue number")
    parser.add_argument("--batch", action="store_true", help="Use batch API (50% cheaper, 24hr turnaround)")
    parser.add_argument("--check_batch", type=str, default=None, help="Check batch status and download results")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    # Initialize OpenAI client
    from openai import OpenAI
    client = OpenAI(api_key=args.api_key)

    # Check batch status mode
    if args.check_batch:
        check_batch_status(client, args.check_batch, args.output_dir)
        return

    # Load personas
    persona_map = {}
    for pf in sorted(Path(args.persona_dir).glob("P*.json")):
        with open(pf) as f:
            p = json.load(f)
            persona_map[p["persona_id"]] = p
    print(f"Loaded {len(persona_map)} personas")

    if len(persona_map) == 0:
        print("ERROR: No personas found. Run generate_personas.py first.")
        return

    # Generate assignments
    assignments = generate_assignments(persona_map, args.n_dialogues)

    os.makedirs(args.output_dir, exist_ok=True)

    # Batch mode
    if args.batch:
        jsonl_path = os.path.join(args.output_dir, "batch_requests.jsonl")
        prepare_batch_requests(persona_map, assignments, jsonl_path)
        batch_id = submit_batch(client, jsonl_path)

        # Save assignment mapping for later
        mapping_path = os.path.join(args.output_dir, "assignments.json")
        with open(mapping_path, "w") as f:
            json.dump({
                f"TD{i+1:04d}": {"persona_id": pid, "orientation": orient, "n_turns": nt}
                for i, (pid, orient, nt) in enumerate(assignments)
            }, f, indent=2)
        print(f"Assignment mapping saved to {mapping_path}")
        return

    # Real-time mode
    print(f"\nGenerating {args.n_dialogues} dialogues (starting from {args.start_from})...")
    print(f"Model: {args.model}")
    print(f"Estimated cost: ~${args.n_dialogues * 0.20:.0f}-{args.n_dialogues * 0.25:.0f}")
    print()

    success = 0
    failed = 0
    failed_ids = []

    for i, (persona_id, orientation, n_turns) in enumerate(tqdm(assignments, desc="Generating")):
        dialogue_id = f"TD{i+1:04d}"

        # Skip if already done or before start_from
        if (i + 1) < args.start_from:
            continue
        
        out_path = os.path.join(args.output_dir, f"{dialogue_id}.json")
        if os.path.exists(out_path):
            success += 1
            continue

        persona = persona_map[persona_id]
        tqdm.write(f"  {dialogue_id}: {persona_id} ({persona['clinical']['severity']}) × {orientation} × {n_turns} turns")

        result = generate_single_dialogue(
            client, persona, orientation, n_turns, model=args.model
        )

        if result is not None:
            result["dialogue_id"] = dialogue_id
            result["method"] = "gpt4_generated"

            with open(out_path, "w") as f:
                json.dump(result, f, indent=2)
            success += 1
        else:
            failed += 1
            failed_ids.append(dialogue_id)

        # Rate limiting: ~1 req/sec for real-time API
        time.sleep(1.0)

        # Progress checkpoint every 50
        if (i + 1) % 50 == 0:
            tqdm.write(f"  Checkpoint: {success} success, {failed} failed")

    # Summary
    print(f"\n{'='*50}")
    print(f"Generation complete!")
    print(f"  Success: {success}")
    print(f"  Failed: {failed}")
    if failed_ids:
        print(f"  Failed IDs: {failed_ids}")
        print(f"  Rerun with: --start_from <ID> to retry")

    # Save summary
    summary = {
        "total_requested": args.n_dialogues,
        "success": success,
        "failed": failed,
        "failed_ids": failed_ids,
        "model": args.model,
        "seed": args.seed,
    }
    summary_path = os.path.join(args.output_dir, "generation_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
