"""
train_strategy_rl.py
Train strategy-level policy via PPO on 8 behavioral strategies.
State: [emotional(4) + SBERT(768) + phase(64) + memory(768)] → policy MLP → 8 strategies

Usage:
    # Phase 1: SFT warm-start on GPT-4/Claude labeled strategies
    python train_strategy_rl.py --mode sft \
        --dialogue_dir data/training_dialogues/ \
        --output_dir models/strategy_rl/

    # Phase 2: PPO fine-tuning
    python train_strategy_rl.py --mode ppo \
        --dialogue_dir data/training_dialogues/ \
        --pcs_model_dir models/pcs_classifier/ \
        --pretrained models/strategy_rl/sft_policy.pt \
        --output_dir models/strategy_rl/

SLURM: 1-2×H100, ~22 GPU-hours total (2 SFT + 20 PPO)
"""

import argparse
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

STRATEGIES = [
    "minimal_response", "negative_interpretation", "self_deprecation",
    "emotional_expression", "resistance", "partial_engagement",
    "avoidance", "rumination",
]
STRATEGY_TO_IDX = {s: i for i, s in enumerate(STRATEGIES)}
N_STRATEGIES = len(STRATEGIES)

PHASES = ["opening", "exploration", "working", "closing"]
PHASE_TO_IDX = {p: i for i, p in enumerate(PHASES)}


class StateEncoder(nn.Module):
    """Encode multi-modal state into fixed-dim vector."""
    def __init__(self, emotion_dim=4, sbert_dim=384, phase_dim=64, memory_dim=768, hidden_dim=512):
        super().__init__()
        self.emotion_proj = nn.Linear(emotion_dim, 64)
        self.sbert_proj = nn.Linear(sbert_dim, 256)
        self.phase_embed = nn.Embedding(len(PHASES), phase_dim)
        self.memory_proj = nn.Linear(memory_dim, 128)
        self.output_dim = 64 + 256 + phase_dim + 128  # = 512

    def forward(self, emotion, sbert_emb, phase_idx, memory_emb):
        e = torch.relu(self.emotion_proj(emotion))
        s = torch.relu(self.sbert_proj(sbert_emb))
        p = self.phase_embed(phase_idx)
        m = torch.relu(self.memory_proj(memory_emb))
        return torch.cat([e, s, p, m], dim=-1)


class PolicyNetwork(nn.Module):
    """2-layer MLP policy: state → strategy logits."""
    def __init__(self, input_dim=512, hidden_dim=256, n_actions=N_STRATEGIES, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, state):
        return self.net(state)

    def get_action(self, state, deterministic=False):
        logits = self.forward(state)
        dist = Categorical(logits=logits)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy()


class ValueNetwork(nn.Module):
    """2-layer MLP value function: state → scalar."""
    def __init__(self, input_dim=512, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        return self.net(state).squeeze(-1)


class RolloutBuffer:
    """Stores trajectories for PPO updates."""
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def add(self, state, action, log_prob, reward, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, gamma=0.99, lam=0.95):
        """Compute Generalized Advantage Estimation."""
        advantages = []
        gae = 0
        values = self.values + [0]  # bootstrap with 0 for terminal

        for t in reversed(range(len(self.rewards))):
            delta = self.rewards[t] + gamma * values[t+1] * (1 - self.dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)

        returns = [a + v for a, v in zip(advantages, self.values)]
        return advantages, returns

    def clear(self):
        self.__init__()


def get_phase(turn_id, total_turns):
    """Determine conversation phase from turn position."""
    ratio = turn_id / total_turns
    if ratio < 0.25:
        return "opening"
    elif ratio < 0.5:
        return "exploration"
    elif ratio < 0.75:
        return "working"
    else:
        return "closing"


def extract_states_from_dialogues(dialogues, sbert_model, device):
    """Extract (state, action) pairs from labeled training dialogues for SFT."""
    pairs = []

    for dialogue in tqdm(dialogues, desc="Extracting states"):
        turns = dialogue.get("turns", [])
        total_turns = len(turns)
        memory_emb = torch.zeros(768)  # simplified: no memory for SFT

        for i, turn in enumerate(turns):
            if turn["speaker"] != "patient":
                continue
            if "strategy" not in turn or "emotional_state" not in turn:
                continue

            strategy = turn["strategy"]
            if strategy not in STRATEGY_TO_IDX:
                continue

            # Emotional state
            es = turn["emotional_state"]
            emotion = torch.tensor([
                es.get("energy", 5), es.get("hopefulness", 5),
                es.get("defensiveness", 5), es.get("engagement", 5)
            ], dtype=torch.float32) / 10.0  # normalize to [0,1]

            # Therapist utterance embedding (previous turn)
            therapist_utt = ""
            if i > 0 and turns[i-1]["speaker"] == "therapist":
                therapist_utt = turns[i-1].get("utterance", "")
            sbert_emb = sbert_model.encode(therapist_utt, convert_to_tensor=True, device=device).clone()

            # Phase
            phase = get_phase(turn["turn_id"], total_turns)
            phase_idx = PHASE_TO_IDX[phase]

            pairs.append({
                "emotion": emotion,
                "sbert_emb": sbert_emb.cpu(),
                "phase_idx": phase_idx,
                "memory_emb": memory_emb,
                "action": STRATEGY_TO_IDX[strategy],
            })

    return pairs


def train_sft(args):
    """Phase 1: Supervised pre-training on labeled strategy data."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load dialogues
    dialogues = []
    for f in sorted(Path(args.dialogue_dir).glob("TD*.json")):
        with open(f) as fh:
            dialogues.append(json.load(fh))
    print(f"Loaded {len(dialogues)} dialogues")

    # SBERT
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))

    # Extract state-action pairs
    pairs = extract_states_from_dialogues(dialogues, sbert, device)
    print(f"Extracted {len(pairs)} state-action pairs")

    # Build models
    encoder = StateEncoder().to(device)
    policy = PolicyNetwork().to(device)
    optimizer = optim.Adam(list(encoder.parameters()) + list(policy.parameters()), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    # Training
    os.makedirs(args.output_dir, exist_ok=True)
    best_acc = 0

    for epoch in range(args.sft_epochs):
        random.shuffle(pairs)
        total_loss = 0
        correct = 0

        for i in range(0, len(pairs), args.batch_size):
            batch = pairs[i:i+args.batch_size]

            emotions = torch.stack([p["emotion"] for p in batch]).to(device)
            sbert_embs = torch.stack([p["sbert_emb"] for p in batch]).to(device)
            phase_idxs = torch.tensor([p["phase_idx"] for p in batch]).to(device)
            memory_embs = torch.stack([p["memory_emb"] for p in batch]).to(device)
            actions = torch.tensor([p["action"] for p in batch]).to(device)

            state = encoder(emotions, sbert_embs, phase_idxs, memory_embs)
            logits = policy(state)
            loss = criterion(logits, actions)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(policy.parameters()), 1.0
            )
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(-1) == actions).sum().item()

        acc = correct / len(pairs)
        avg_loss = total_loss / (len(pairs) // args.batch_size + 1)
        print(f"Epoch {epoch+1}/{args.sft_epochs}: loss={avg_loss:.4f}, acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save({
                "encoder": encoder.state_dict(),
                "policy": policy.state_dict(),
            }, os.path.join(args.output_dir, "sft_policy.pt"))
            print(f"  ✓ Saved (acc={acc:.4f})")

    print(f"SFT complete. Best acc: {best_acc:.4f}")


def train_ppo(args):
    """Phase 2: PPO fine-tuning with reward model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load reward model
    from reward_model import RewardModel
    reward_fn = RewardModel(args.pcs_model_dir, device=str(device))

    # Load dialogues for environment
    dialogues = []
    for f in sorted(Path(args.dialogue_dir).glob("TD*.json")):
        with open(f) as fh:
            dialogues.append(json.load(fh))

    # Load personas
    persona_map = {}
    for f in sorted(Path(args.persona_dir).glob("P*.json")):
        with open(f) as fh:
            p = json.load(fh)
            persona_map[p["persona_id"]] = p

    # SBERT
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))

    # Build models
    encoder = StateEncoder().to(device)
    policy = PolicyNetwork().to(device)
    value_net = ValueNetwork().to(device)

    # Load SFT pretrained weights
    if args.pretrained and os.path.exists(args.pretrained):
        ckpt = torch.load(args.pretrained, map_location=device)
        encoder.load_state_dict(ckpt["encoder"])
        policy.load_state_dict(ckpt["policy"])
        print(f"Loaded pretrained from {args.pretrained}")

    optimizer = optim.Adam(
        list(encoder.parameters()) + list(policy.parameters()) + list(value_net.parameters()),
        lr=args.lr
    )

    # PPO Training
    os.makedirs(args.output_dir, exist_ok=True)
    best_avg_reward = -float("inf")
    episode_rewards = []

    for episode in tqdm(range(args.n_episodes), desc="PPO Training"):
        # Sample a random dialogue as environment
        dialogue = random.choice(dialogues)
        persona = persona_map.get(dialogue.get("persona_id"))
        if persona is None:
            continue

        severity = persona["clinical"]["severity"]
        beliefs = " | ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
        persona_summary = f"Severity: {severity}. Beliefs: {beliefs}."

        turns = dialogue["turns"]
        total_turns = len(turns)
        buffer = RolloutBuffer()
        hopefulness_history = []
        ep_reward = 0

        for i, turn in enumerate(turns):
            if turn["speaker"] != "patient":
                continue

            # Build state
            es = turn.get("emotional_state", {"energy": 5, "hopefulness": 5, "defensiveness": 5, "engagement": 5})
            emotion = torch.tensor([es["energy"], es["hopefulness"], es["defensiveness"], es["engagement"]],
                                   dtype=torch.float32).unsqueeze(0).to(device) / 10.0
            hopefulness_history.append(es["hopefulness"])

            therapist_utt = turns[i-1].get("utterance", "") if i > 0 and turns[i-1]["speaker"] == "therapist" else ""
            sbert_emb = sbert.encode(therapist_utt, convert_to_tensor=True, device=device).clone().unsqueeze(0)

            phase = get_phase(turn["turn_id"], total_turns)
            phase_idx = torch.tensor([PHASE_TO_IDX[phase]]).to(device)
            memory_emb = torch.zeros(1, 768).to(device)

            # Get action
            state = encoder(emotion, sbert_emb, phase_idx, memory_emb)
            action, log_prob, entropy = policy.get_action(state)
            value = value_net(state)

            # Get reward (using the actual utterance from training data)
            strategy_name = STRATEGIES[action.item()]
            utterance = turn.get("utterance", "")
            reward_dict = reward_fn.compute_reward(
                persona_summary, utterance, severity, strategy_name, hopefulness_history
            )
            reward = reward_dict["total"]

            # Entropy bonus
            reward += args.entropy_coef * entropy.item()

            done = (i >= len(turns) - 2)
            buffer.add(
                state.detach(), action.detach(), log_prob.detach(),
                reward, value.item(), float(done)
            )
            ep_reward += reward

        episode_rewards.append(ep_reward)

        # PPO update every batch_size episodes
        if (episode + 1) % args.batch_size == 0 and len(buffer.states) > 0:
            advantages, returns = buffer.compute_gae(args.gamma, args.lam)
            advantages = torch.tensor(advantages, dtype=torch.float32).to(device)
            returns = torch.tensor(returns, dtype=torch.float32).to(device)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            old_log_probs = torch.stack(buffer.log_probs).to(device)
            states = torch.cat(buffer.states).to(device)
            actions = torch.stack(buffer.actions).to(device)

            for _ in range(args.ppo_epochs):
                logits = policy(states)
                dist = Categorical(logits=logits)
                new_log_probs = dist.log_prob(actions)
                entropy = dist.entropy().mean()
                values = value_net(states)

                # PPO clipped objective
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = 0.5 * (returns - values).pow(2).mean()

                # KL penalty
                kl = (old_log_probs - new_log_probs).mean()

                loss = policy_loss + value_loss - args.entropy_coef * entropy + args.kl_beta * kl

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(policy.parameters()) + list(value_net.parameters()),
                    1.0
                )
                optimizer.step()

            buffer.clear()

            # Log
            avg_reward = np.mean(episode_rewards[-args.batch_size:])
            if (episode + 1) % (args.batch_size * 5) == 0:
                tqdm.write(f"  Episode {episode+1}: avg_reward={avg_reward:.4f}")

            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                torch.save({
                    "encoder": encoder.state_dict(),
                    "policy": policy.state_dict(),
                    "value": value_net.state_dict(),
                    "episode": episode,
                    "avg_reward": avg_reward,
                }, os.path.join(args.output_dir, "ppo_best.pt"))

    # Save final
    torch.save({
        "encoder": encoder.state_dict(),
        "policy": policy.state_dict(),
        "value": value_net.state_dict(),
        "episode_rewards": episode_rewards,
    }, os.path.join(args.output_dir, "ppo_final.pt"))

    print(f"PPO complete. Best avg reward: {best_avg_reward:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["sft", "ppo"])
    parser.add_argument("--dialogue_dir", type=str, default="data/training_dialogues/")
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--pcs_model_dir", type=str, default="models/pcs_classifier/")
    parser.add_argument("--output_dir", type=str, default="models/strategy_rl/")
    parser.add_argument("--pretrained", type=str, default=None)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--sft_epochs", type=int, default=20)
    parser.add_argument("--n_episodes", type=int, default=10000)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_beta", type=float, default=0.02)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.mode == "sft":
        train_sft(args)
    else:
        train_ppo(args)


if __name__ == "__main__":
    main()
