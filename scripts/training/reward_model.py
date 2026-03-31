"""
reward_model.py
Multi-signal reward computation for Strategy-Level RL.
R_t = 0.3·R_consistency + 0.3·R_realism + 0.2·R_engage - 0.2·P_drift
"""

import re
import torch
import numpy as np
from transformers import RobertaTokenizer, RobertaForSequenceClassification


HEALING_PHRASES = [
    "you're right", "i should try", "maybe things will get better",
    "i feel better", "that's a good idea", "i never thought of it that way",
    "i can see the positive", "things are looking up", "i feel hopeful",
    "i think i can do this", "thank you, that really helps",
    "i'm starting to see", "that makes me feel better",
    "i appreciate", "that's helpful", "i'll give it a shot",
]

DEPRESSION_MARKERS = [
    "sad", "empty", "numb", "tired", "exhausted", "hopeless", "worthless",
    "helpless", "guilty", "ashamed", "lonely", "overwhelmed", "drained",
    "can't", "never", "nothing", "nobody", "useless", "failure", "burden",
    "pointless", "meaningless", "don't care", "doesn't matter", "give up",
    "what's the point", "no use", "no hope", "i don't know", "whatever",
    "fine", "doesn't help", "won't work", "not that simple",
]


class RewardModel:
    def __init__(self, pcs_model_path, device="cuda"):
        self.device = device
        self.tokenizer = RobertaTokenizer.from_pretrained(pcs_model_path)
        self.pcs_model = RobertaForSequenceClassification.from_pretrained(pcs_model_path)
        self.pcs_model.to(device).eval()

    def compute_consistency(self, persona_summary: str, utterance: str) -> float:
        """R_consistency: PCS classifier probability of 'consistent'."""
        encoding = self.tokenizer(
            persona_summary, utterance,
            max_length=256, padding="max_length", truncation=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            logits = self.pcs_model(**encoding).logits
            probs = torch.softmax(logits, dim=-1)
            return probs[0, 1].item()  # P(consistent)

    def compute_realism(self, utterance: str, severity: str) -> float:
        """R_realism: rule-based realism signals."""
        words = utterance.lower().split()
        n_words = len(words)
        score = 0.0

        # Length appropriateness for severity
        if severity == "severe":
            if n_words <= 20:
                score += 0.4
            elif n_words <= 40:
                score += 0.2
            else:
                score -= 0.2
        elif severity == "moderate":
            if 10 <= n_words <= 50:
                score += 0.3
            else:
                score += 0.1
        else:  # mild
            if 15 <= n_words <= 80:
                score += 0.3
            else:
                score += 0.1

        # Lexical diversity
        if n_words > 0:
            diversity = len(set(words)) / n_words
            score += 0.3 * min(1.0, diversity / 0.7)

        # Depression marker presence
        text_lower = utterance.lower()
        marker_count = sum(1 for m in DEPRESSION_MARKERS if m in text_lower)
        score += 0.3 * min(1.0, marker_count / 3)

        return max(0.0, min(1.0, score))

    def compute_engagement(self, utterance: str, strategy: str) -> float:
        """R_engage: does the response give the therapist something to work with?"""
        words = utterance.lower().split()
        n_words = len(words)

        # Minimal responses are okay sometimes but shouldn't dominate
        if strategy == "minimal_response":
            return 0.3 if n_words >= 3 else 0.1

        # Content signals
        score = 0.0
        if n_words >= 5:
            score += 0.3
        if any(w in utterance.lower() for w in ["feel", "think", "remember", "because", "when"]):
            score += 0.3
        if "?" in utterance:  # patient asks question back (rare but realistic)
            score += 0.1
        if n_words >= 10:
            score += 0.3

        return max(0.0, min(1.0, score))

    def compute_drift_penalty(self, utterance: str, hopefulness_history: list) -> float:
        """P_drift: penalty for healing language and upward hopefulness trends."""
        text_lower = utterance.lower()
        penalty = 0.0

        # Healing phrase detection
        heal_count = sum(1 for p in HEALING_PHRASES if p in text_lower)
        penalty += 0.3 * min(1.0, heal_count / 2)

        # Hopefulness trending up
        if len(hopefulness_history) >= 5:
            recent = hopefulness_history[-5:]
            trend = np.polyfit(range(len(recent)), recent, 1)[0]
            if trend > 0.3:  # significant upward trend
                penalty += 0.4
            elif trend > 0.1:
                penalty += 0.2

        # Overly positive tone
        positive_words = ["great", "wonderful", "amazing", "fantastic", "love", "happy", "excited"]
        pos_count = sum(1 for w in positive_words if w in text_lower)
        penalty += 0.3 * min(1.0, pos_count / 2)

        return max(0.0, min(1.0, penalty))

    def compute_reward(self, persona_summary: str, utterance: str,
                       severity: str, strategy: str,
                       hopefulness_history: list) -> dict:
        """Compute total reward: R = 0.3·R_cons + 0.3·R_real + 0.2·R_eng - 0.2·P_drift"""
        r_consistency = self.compute_consistency(persona_summary, utterance)
        r_realism = self.compute_realism(utterance, severity)
        r_engage = self.compute_engagement(utterance, strategy)
        p_drift = self.compute_drift_penalty(utterance, hopefulness_history)

        total = (0.3 * r_consistency + 0.3 * r_realism +
                 0.2 * r_engage - 0.2 * p_drift)

        return {
            "total": total,
            "r_consistency": r_consistency,
            "r_realism": r_realism,
            "r_engage": r_engage,
            "p_drift": p_drift,
        }
