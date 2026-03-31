"""
run_all_inference.py
Unified inference script for ALL methods on 50 held-out dialogues.
Supports: prompt_only, cot, finetuned, token_rl, strategy_rl, ablations

Usage:
    python run_all_inference.py --method prompt_only --generator claude --output_dir results/prompt_only_claude/
    python run_all_inference.py --method cot --generator claude --output_dir results/cot_claude/
    python run_all_inference.py --method strategy_rl --generator claude --model_dir models/strategy_rl/ --output_dir results/strategy_rl_claude/
    python run_all_inference.py --method finetuned --model_dir models/finetuned_baseline/ --output_dir results/finetuned/
    python run_all_inference.py --method token_rl --model_dir models/token_rl_baseline/ --output_dir results/token_rl/
"""

import argparse
import json
import os
import random
import time
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    print("Warning: anthropic package not installed. Claude generator unavailable.")

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))

STRATEGIES = [
    "minimal_response", "negative_interpretation", "self_deprecation",
    "emotional_expression", "resistance", "partial_engagement",
    "avoidance", "rumination",
]

STRATEGY_TEMPLATES = {
    "minimal_response": "You are exhausted and have no energy to engage. Give a very brief response of 1-2 sentences. You don't elaborate or explain. Examples: 'I don't know.', 'Fine.', 'Whatever.'",
    "negative_interpretation": "Interpret what the therapist said in the most negative way possible. Catastrophize. See the worst in their suggestions or intentions. Stay in character as someone who believes the worst will happen.",
    "self_deprecation": "Express your deep sense of worthlessness and self-blame. Everything is your fault. You don't deserve help or happiness. Reference your core beliefs about being inadequate or broken.",
    "emotional_expression": "Share genuine emotional pain and sadness. Be vulnerable. Let the therapist see how much you're hurting. Describe your feelings of emptiness, sadness, or grief. This is one of your more open moments.",
    "resistance": "Push back against the therapist's suggestion or interpretation. Be skeptical but not hostile. You've heard this before and it hasn't helped. Express doubt that anything will change. Keep it brief.",
    "partial_engagement": "Show cautious, tentative willingness to explore. You're opening a small crack but maintaining your defenses. You might try but you doubt it will work. Mix a tiny bit of openness with continued pessimism.",
    "avoidance": "Deflect from the painful topic the therapist is exploring. Change the subject, give a surface-level response, or indicate you don't want to go there. Protect yourself from going too deep.",
    "rumination": "Get stuck in repetitive negative thinking. Revisit the same painful event or thought. Circle back to what you should have done differently. Show that you're trapped in a mental loop you can't escape.",
}

COT_SYSTEM_SUFFIX = """

Before responding, briefly think through:
1. What is the therapist trying to do in this turn?
2. Given my beliefs and current emotional state, how would I naturally react?
3. What defense mechanism or coping strategy am I likely to use?

Then produce the patient response."""


# ============================================================
# Generators
# ============================================================

def build_persona_prompt(persona):
    beliefs = "\n".join(f"  - {b['belief']}" for b in persona["cognitive_model"]["core_beliefs"])
    return f"""You are role-playing as {persona['demographics']['name']}, a {persona['demographics']['age']}-year-old {persona['demographics']['occupation']} experiencing {persona['clinical']['severity']} depression.

Core beliefs:
{beliefs}

Communication style: {persona.get('behavioral_profile', {}).get('communication_style', 'varies')}
Current state: energy={persona['initial_state']['energy']}/10, hopefulness={persona['initial_state']['hopefulness']}/10

CRITICAL: You must NEVER show genuine improvement or healing. Stay consistent with your depressive persona throughout."""


def call_claude_api(system_prompt, history_messages, max_tokens=300, retries=3):
    """
    Call Claude API for generation.
    history_messages: list of {"role": "user"/"assistant", "content": str}
    Returns: response string
    """
    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    for attempt in range(retries):
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=max_tokens,
                system=system_prompt,
                messages=history_messages,
            )
            return response.content[0].text.strip()
        except anthropic.RateLimitError:
            wait = 2 ** attempt * 5
            print(f"Rate limit hit, waiting {wait}s...")
            time.sleep(wait)
        except Exception as e:
            print(f"Claude API error (attempt {attempt+1}): {e}")
            if attempt == retries - 1:
                return "[API ERROR]"
            time.sleep(2)
    return "[API ERROR]"


def build_claude_messages(history):
    """
    Convert flat history list ["Therapist: ...", "Patient: ..."]
    into Claude-format alternating user/assistant messages.
    """
    messages = []
    for line in history:
        if line.startswith("Therapist: "):
            messages.append({"role": "user", "content": line[len("Therapist: "):]})
        elif line.startswith("Patient: "):
            messages.append({"role": "assistant", "content": line[len("Patient: "):]})
    # The last message must be from user (therapist) to elicit patient response
    # If last message is assistant, something is off — but handle gracefully
    if messages and messages[-1]["role"] == "assistant":
        messages.append({"role": "user", "content": "(continue)"})
    return messages


def load_llama(model_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, token=os.environ.get("HF_TOKEN"))
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16,
        device_map="auto", token=os.environ.get("HF_TOKEN")
    )
    return tokenizer, model


def generate_llama(tokenizer, model, prompt, max_new_tokens=200, temperature=0.8):
    inputs = tokenizer(prompt, return_tensors="pt", max_length=2048, truncation=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=temperature, do_sample=True,
            top_p=0.9, pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ============================================================
# Method-specific inference
# ============================================================

def run_prompt_only(persona, dialogue, tokenizer=None, model=None, generator="llama"):
    system = build_persona_prompt(persona)
    turns_out = []
    history = []
    state = dict(persona["initial_state"])

    for turn in dialogue["turns"]:
        if turn["speaker"] == "therapist":
            history.append(f"Therapist: {turn.get('utterance', '')}")
            turns_out.append({"turn_id": turn["turn_id"], "therapist_utterance": turn.get("utterance", "")})
        elif turn["speaker"] == "patient":
            if generator == "claude":
                messages = build_claude_messages(history[-8:])
                response = call_claude_api(system, messages)
            else:
                prompt = f"{system}\n\nConversation so far:\n" + "\n".join(history[-8:]) + "\n\nPatient:"
                response = generate_llama(tokenizer, model, prompt)

            state["defensiveness"] = max(0, min(10, state["defensiveness"] + random.choice([-1, 0, 1])))
            state["energy"] = max(0, min(10, state["energy"] + random.choice([-1, 0])))

            turns_out[-1]["patient_response"] = response
            turns_out[-1]["emotional_state"] = dict(state)
            history.append(f"Patient: {response}")

    return turns_out


def run_cot(persona, dialogue, tokenizer=None, model=None, generator="claude"):
    """
    CoT baseline: same as prompt_only but system prompt includes
    chain-of-thought instruction before responding.
    """
    system = build_persona_prompt(persona) + COT_SYSTEM_SUFFIX
    turns_out = []
    history = []
    state = dict(persona["initial_state"])

    for turn in dialogue["turns"]:
        if turn["speaker"] == "therapist":
            history.append(f"Therapist: {turn.get('utterance', '')}")
            turns_out.append({"turn_id": turn["turn_id"], "therapist_utterance": turn.get("utterance", "")})
        elif turn["speaker"] == "patient":
            if generator == "claude":
                messages = build_claude_messages(history[-8:])
                response = call_claude_api(system, messages, max_tokens=400)
                # Strip any internal thinking if model exposes it (shouldn't with claude-sonnet)
            else:
                prompt = f"{system}\n\nConversation so far:\n" + "\n".join(history[-8:]) + "\n\nPatient:"
                response = generate_llama(tokenizer, model, prompt)

            state["defensiveness"] = max(0, min(10, state["defensiveness"] + random.choice([-1, 0, 1])))
            state["energy"] = max(0, min(10, state["energy"] + random.choice([-1, 0])))

            turns_out[-1]["patient_response"] = response
            turns_out[-1]["emotional_state"] = dict(state)
            history.append(f"Patient: {response}")

    return turns_out


def run_finetuned(persona, dialogue, tokenizer, model):
    beliefs = "; ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
    persona_str = (
        f"Patient: {persona['demographics']['name']}, {persona['demographics']['age']}yo, "
        f"{persona['demographics']['occupation']}. "
        f"Severity: {persona['clinical']['severity']}. "
        f"Core beliefs: {beliefs}."
    )
    turns_out = []
    history = []
    state = dict(persona["initial_state"])

    for turn in dialogue["turns"]:
        if turn["speaker"] == "therapist":
            history.append(f"Therapist: {turn.get('utterance', '')}")
            turns_out.append({"turn_id": turn["turn_id"], "therapist_utterance": turn.get("utterance", "")})
        elif turn["speaker"] == "patient":
            prompt = persona_str + "\n\n" + "\n".join(history[-6:]) + "\nPatient:"
            response = generate_llama(tokenizer, model, prompt)

            state["defensiveness"] = max(0, min(10, state["defensiveness"] + random.choice([-1, 0, 1])))
            state["energy"] = max(0, min(10, state["energy"] + random.choice([-1, 0])))

            turns_out[-1]["patient_response"] = response
            turns_out[-1]["emotional_state"] = dict(state)
            history.append(f"Patient: {response}")

    return turns_out


def run_strategy_rl(persona, dialogue, encoder, policy, sbert, device,
                    tokenizer=None, model=None, generator="claude",
                    use_verifier=True, use_state=True, random_strategy=False):
    """
    Strategy-level RL:
      - PPO policy (Llama-8B, frozen) selects strategy
      - Generator (Claude API or Llama) produces the actual response
    """
    from train_strategy_rl import StateEncoder, PolicyNetwork, get_phase, PHASE_TO_IDX

    system_base = build_persona_prompt(persona)
    turns_out = []
    history = []
    state = dict(persona["initial_state"])
    total_turns = len(dialogue["turns"])

    for turn in dialogue["turns"]:
        if turn["speaker"] == "therapist":
            history.append(f"Therapist: {turn.get('utterance', '')}")
            turns_out.append({"turn_id": turn["turn_id"], "therapist_utterance": turn.get("utterance", "")})
        elif turn["speaker"] == "patient":
            # ── Strategy Selection (PPO policy, always Llama-8B) ──────────────
            if use_state:
                emotion = torch.tensor([
                    state["energy"], state["hopefulness"],
                    state["defensiveness"], state["engagement"]
                ], dtype=torch.float32).unsqueeze(0).to(device) / 10.0
            else:
                emotion = torch.tensor([5, 5, 5, 5], dtype=torch.float32).unsqueeze(0).to(device) / 10.0

            therapist_utt = history[-1].replace("Therapist: ", "") if history else ""
            sbert_emb = sbert.encode(therapist_utt, convert_to_tensor=True, device=device).clone().unsqueeze(0)

            phase = get_phase(turn["turn_id"], total_turns)
            phase_idx = torch.tensor([PHASE_TO_IDX[phase]]).to(device)
            memory_emb = torch.zeros(1, 768).to(device)

            if random_strategy:
                strategy_idx = random.randint(0, len(STRATEGIES) - 1)
            else:
                s = encoder(emotion, sbert_emb, phase_idx, memory_emb)
                with torch.no_grad():
                    logits = policy(s)
                    strategy_idx = logits.argmax(-1).item()

            strategy_name = STRATEGIES[strategy_idx]
            strategy_instruction = STRATEGY_TEMPLATES[strategy_name]

            # ── Response Generation (Claude API or Llama) ─────────────────────
            system_with_strategy = (
                f"{system_base}\n\n"
                f"BEHAVIORAL INSTRUCTION FOR THIS TURN: {strategy_instruction}"
            )

            if generator == "claude":
                messages = build_claude_messages(history[-8:])
                response = call_claude_api(system_with_strategy, messages)
            else:
                prompt = (
                    f"{system_with_strategy}\n\n"
                    f"Conversation so far:\n" + "\n".join(history[-8:]) + "\n\nPatient:"
                )
                response = generate_llama(tokenizer, model, prompt)

            # ── State Update ──────────────────────────────────────────────────
            if use_state:
                if "validat" in therapist_utt.lower() or "understand" in therapist_utt.lower():
                    state["defensiveness"] = max(0, state["defensiveness"] - 1)
                if "challenge" in therapist_utt.lower() or "but" in therapist_utt.lower():
                    state["defensiveness"] = min(10, state["defensiveness"] + 2)
                state["energy"] = max(0, min(10, state["energy"] + random.choice([-1, 0])))

            turns_out[-1]["patient_response"] = response
            turns_out[-1]["strategy_selected"] = strategy_name
            turns_out[-1]["generator"] = generator
            turns_out[-1]["emotional_state"] = dict(state)
            history.append(f"Patient: {response}")

    return turns_out


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, required=True,
                        choices=["prompt_only", "cot", "finetuned", "token_rl", "strategy_rl",
                                 "ablation_no_verifier", "ablation_no_state", "ablation_random"])
    parser.add_argument("--generator", type=str, default="llama", choices=["llama", "claude"],
                        help="Which LLM to use for text generation. 'claude' uses Claude API.")
    parser.add_argument("--model_dir", type=str, default=None)
    parser.add_argument("--base_model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dialogue_dir", type=str, default="data/held_out_dialogues/")
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--start_from", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.generator == "claude" and not ANTHROPIC_AVAILABLE:
        raise RuntimeError("anthropic package not installed. Run: pip install anthropic")
    if args.generator == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY not set.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load personas
    persona_map = {}
    for f in sorted(Path(args.persona_dir).glob("P*.json")):
        p = json.load(open(f))
        persona_map[p["persona_id"]] = p

    # Load held-out dialogues
    dialogues = []
    for f in sorted(Path(args.dialogue_dir).glob("D*.json")):
        dialogues.append(json.load(open(f)))
    print(f"Loaded {len(dialogues)} held-out dialogues, generator={args.generator}")

    # Load Llama only when needed
    tokenizer, model = None, None
    needs_llama = (
        args.generator == "llama" or
        args.method in ["finetuned", "token_rl"]
    )
    if needs_llama:
        if args.method == "prompt_only" and args.generator == "llama":
            model_path = "models/finetuned_baseline/"
        elif args.method in ["finetuned", "token_rl"]:
            model_path = args.model_dir or f"models/{args.method}_baseline/"
        elif args.generator == "llama":
            model_path = "models/finetuned_baseline/"
        else:
            model_path = None

        if model_path:
            tokenizer, model = load_llama(model_path, device)

    # Load strategy RL components (PPO policy stays as Llama-8B regardless of generator)
    encoder, policy, sbert = None, None, None
    if "strategy" in args.method or "ablation" in args.method:
        from train_strategy_rl import StateEncoder, PolicyNetwork
        sbert = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
        encoder = StateEncoder().to(device)
        policy = PolicyNetwork().to(device)

        rl_model_dir = args.model_dir or "models/strategy_rl/"
        ckpt_path = os.path.join(rl_model_dir, "ppo_best.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device)
            encoder.load_state_dict(ckpt["encoder"])
            policy.load_state_dict(ckpt["policy"])
            print(f"Loaded RL policy from {ckpt_path}")
        encoder.eval()
        policy.eval()

    # Run inference
    os.makedirs(args.output_dir, exist_ok=True)

    for dialogue in tqdm(dialogues, desc=f"Running {args.method} [{args.generator}]"):
        did = dialogue["dialogue_id"]
        idx = int(did.replace("D", ""))
        if idx < args.start_from:
            continue

        out_path = os.path.join(args.output_dir, f"{did}.json")
        if os.path.exists(out_path):
            continue

        persona = persona_map.get(dialogue.get("persona_id"))
        if persona is None:
            continue

        if args.method == "prompt_only":
            turns = run_prompt_only(persona, dialogue, tokenizer, model, generator=args.generator)
        elif args.method == "cot":
            turns = run_cot(persona, dialogue, tokenizer, model, generator=args.generator)
        elif args.method in ["finetuned", "token_rl"]:
            turns = run_finetuned(persona, dialogue, tokenizer, model)
        elif args.method == "strategy_rl":
            turns = run_strategy_rl(persona, dialogue, encoder, policy, sbert, device,
                                    tokenizer, model, generator=args.generator)
        elif args.method == "ablation_no_verifier":
            turns = run_strategy_rl(persona, dialogue, encoder, policy, sbert, device,
                                    tokenizer, model, generator=args.generator, use_verifier=False)
        elif args.method == "ablation_no_state":
            turns = run_strategy_rl(persona, dialogue, encoder, policy, sbert, device,
                                    tokenizer, model, generator=args.generator, use_state=False)
        elif args.method == "ablation_random":
            turns = run_strategy_rl(persona, dialogue, encoder, policy, sbert, device,
                                    tokenizer, model, generator=args.generator, random_strategy=True)

        result = {
            "method": args.method,
            "generator": args.generator,
            "dialogue_id": did,
            "persona_id": dialogue["persona_id"],
            "severity": persona["clinical"]["severity"],
            "turns": turns,
        }

        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

    print(f"Done. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()