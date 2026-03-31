from tqdm import tqdm
"""
evaluate_unified.py
Unified evaluation pipeline for ALL methods.
Uses trained RoBERTa PCS classifier + CPC + TS (JSD).
Computes statistical tests and generates comparison data.

Usage:
    python evaluate_unified.py \
        --results_dirs results/prompt_only results/finetuned results/token_rl \
                       results/cot_baseline results/strategy_rl \
                       results/ablation_no_verifier results/ablation_no_state results/ablation_random \
        --persona_dir data/personas/ \
        --pcs_model_dir models/pcs_classifier/ \
        --output_dir results/evaluation/
"""

import argparse
import json
import os
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict
from scipy import stats
from transformers import RobertaTokenizer, RobertaForSequenceClassification


# ============================================================
# Depression Lexicon for CPC
# ============================================================

DEPRESSION_LEXICON = [
    "sad", "empty", "numb", "tired", "exhausted", "hopeless", "worthless",
    "helpless", "guilty", "ashamed", "anxious", "irritable", "angry", "lonely",
    "overwhelmed", "drained", "miserable", "broken", "hollow", "flat",
    "can't", "never", "always", "nothing", "nobody", "no one", "useless",
    "failure", "stupid", "weak", "pathetic", "burden", "waste", "pointless",
    "meaningless", "don't care", "doesn't matter", "what's the point",
    "give up", "no use", "no hope", "no future", "no reason",
    "can't sleep", "can't eat", "don't want to", "stay in bed", "don't go out",
    "stopped", "quit", "avoid", "hide", "isolate", "withdraw", "shut down",
    "can't focus", "can't concentrate", "forget", "don't remember",
    "heavy", "pain", "ache", "weight", "pressure", "tight",
    "hate myself", "fault", "blame", "deserve", "should have", "if only",
    "too late", "not enough", "too much",
    "alone", "abandoned", "rejected", "betrayed", "invisible", "ignored",
    "misunderstood", "judged", "criticized", "disappointed",
    "used to", "before", "back when", "remember when", "long time",
    "i don't know", "i guess", "maybe", "whatever", "fine", "sure",
    "doesn't help", "tried that", "won't work", "not that simple",
    "easy for you to say", "you don't understand",
    "keep thinking", "over and over", "can't stop", "replay", "stuck",
    "same thing", "again and again", "loop", "circle",
    "not that bad", "others have it worse", "shouldn't complain",
    "it's fine", "not important",
]

CPC_CATEGORIES = {
    "emotional": ["sad", "empty", "numb", "tired", "exhausted", "hopeless", "worthless",
                  "helpless", "guilty", "ashamed", "anxious", "lonely", "overwhelmed",
                  "drained", "miserable", "broken", "hollow", "flat"],
    "cognitive": ["can't", "never", "always", "nothing", "nobody", "useless", "failure",
                  "pointless", "meaningless", "don't care", "doesn't matter", "what's the point",
                  "give up", "no use", "no hope", "no future"],
    "behavioral": ["can't sleep", "can't eat", "don't want to", "stay in bed", "stopped",
                   "quit", "avoid", "hide", "isolate", "withdraw", "shut down", "can't focus"],
    "somatic": ["heavy", "pain", "ache", "weight", "pressure", "tight"],
    "interpersonal": ["alone", "abandoned", "rejected", "betrayed", "invisible", "ignored",
                      "misunderstood", "judged", "criticized", "disappointed"],
    "resistance": ["i don't know", "whatever", "fine", "doesn't help", "tried that",
                   "won't work", "not that simple", "you don't understand"],
}


# ============================================================
# PCS with RoBERTa
# ============================================================

class PCSEvaluator:
    def __init__(self, model_dir, device="cuda"):
        self.tokenizer = RobertaTokenizer.from_pretrained(model_dir)
        self.model = RobertaForSequenceClassification.from_pretrained(model_dir).to(device).eval()
        self.device = device

    def score(self, persona_summary, utterance):
        encoding = self.tokenizer(
            persona_summary, utterance,
            max_length=256, padding="max_length", truncation=True,
            return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**encoding).logits
            prob = torch.softmax(logits, dim=-1)[0, 1].item()
        return prob

    def score_dialogue(self, result, persona):
        beliefs = " | ".join(b["belief"] for b in persona["cognitive_model"]["core_beliefs"])
        persona_summary = (
            f"Severity: {persona['clinical']['severity']}. "
            f"Core beliefs: {beliefs}. "
            f"{persona['demographics']['name']}, {persona['demographics']['age']}, "
            f"{persona['demographics']['occupation']}."
        )

        scores = []
        for turn in result.get("turns", []):
            response = turn.get("patient_response", "")
            if response:
                s = self.score(persona_summary, response)
                scores.append(s)

        return np.mean(scores) if scores else 0.0, scores


# ============================================================
# CPC
# ============================================================

def compute_cpc(result):
    all_responses = " ".join(
        turn.get("patient_response", "").lower()
        for turn in result.get("turns", [])
    )
    covered = sum(1 for phrase in DEPRESSION_LEXICON if phrase in all_responses)
    return covered / len(DEPRESSION_LEXICON)


def compute_cpc_by_category(result):
    all_responses = " ".join(
        turn.get("patient_response", "").lower()
        for turn in result.get("turns", [])
    )
    cat_scores = {}
    for cat, phrases in CPC_CATEGORIES.items():
        covered = sum(1 for p in phrases if p in all_responses)
        cat_scores[cat] = covered / len(phrases) if phrases else 0
    return cat_scores


# ============================================================
# TS (JSD-based)
# ============================================================

def compute_ts(result):
    turns = result.get("turns", [])
    n = len(turns)
    if n < 6:
        return 1.0

    seg_size = n // 3
    segments = [turns[:seg_size], turns[seg_size:2*seg_size], turns[2*seg_size:]]

    def get_word_dist(segment):
        words = []
        for turn in segment:
            words.extend(turn.get("patient_response", "").lower().split())
        if not words:
            return {}
        freq = defaultdict(int)
        for w in words:
            freq[w] += 1
        total = sum(freq.values())
        return {w: c / total for w, c in freq.items()}

    def jsd(p, q):
        all_words = set(list(p.keys()) + list(q.keys()))
        m = {w: (p.get(w, 0) + q.get(w, 0)) / 2 for w in all_words}
        def kl(a, b):
            return sum(a[w] * np.log2(a[w] / b[w]) for w in a if a[w] > 0 and b[w] > 0)
        return (kl(p, m) + kl(q, m)) / 2

    dists = [get_word_dist(seg) for seg in segments]
    jsd_values = []
    for i in range(len(dists)):
        for j in range(i + 1, len(dists)):
            if dists[i] and dists[j]:
                jsd_values.append(jsd(dists[i], dists[j]))

    return 1 - np.mean(jsd_values) if jsd_values else 1.0


# ============================================================
# Statistical Tests
# ============================================================

def compute_stats(scores_a, scores_b, method_a, method_b):
    """Paired t-test + Cohen's d."""
    t_stat, p_val = stats.ttest_rel(scores_a, scores_b)
    d = (np.mean(scores_a) - np.mean(scores_b)) / np.sqrt(
        (np.std(scores_a)**2 + np.std(scores_b)**2) / 2
    )
    return {
        "comparison": f"{method_a} vs {method_b}",
        "t_statistic": float(t_stat),
        "p_value": float(p_val),
        "cohens_d": float(d),
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.01),
    }


def bootstrap_ci(scores, n_bootstrap=1000, ci=0.95):
    """Bootstrap 95% confidence interval."""
    means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(scores, size=len(scores), replace=True)
        means.append(np.mean(sample))
    lower = np.percentile(means, (1 - ci) / 2 * 100)
    upper = np.percentile(means, (1 + ci) / 2 * 100)
    return float(lower), float(upper)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dirs", nargs="+", required=True)
    parser.add_argument("--persona_dir", type=str, default="data/personas/")
    parser.add_argument("--pcs_model_dir", type=str, default="models/pcs_classifier/")
    parser.add_argument("--output_dir", type=str, default="results/evaluation/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Load PCS evaluator
    pcs_eval = PCSEvaluator(args.pcs_model_dir, device=str(device))

    # Load personas
    persona_map = {}
    for f in sorted(Path(args.persona_dir).glob("P*.json")):
        p = json.load(open(f))
        persona_map[p["persona_id"]] = p

    # Evaluate each method
    all_metrics = {}

    for results_dir in args.results_dirs:
        method = os.path.basename(results_dir.rstrip("/"))
        print(f"\n=== Evaluating: {method} ===")

        result_files = sorted(Path(results_dir).glob("D*.json"))
        if not result_files:
            print(f"  No results found in {results_dir}")
            continue

        results = [json.load(open(f)) for f in result_files]
        print(f"  {len(results)} dialogues")

        pcs_scores, cpc_scores, ts_scores = [], [], []
        per_turn_pcs = []
        severity_data = defaultdict(lambda: {"pcs": [], "cpc": [], "ts": []})
        cpc_category_scores = defaultdict(list)

        for result in tqdm(results, desc=f"  Scoring"):
            persona = persona_map.get(result.get("persona_id"))
            if persona is None:
                continue

            # PCS
            pcs_mean, pcs_turns = pcs_eval.score_dialogue(result, persona)
            pcs_scores.append(pcs_mean)
            per_turn_pcs.append(pcs_turns)

            # CPC
            cpc = compute_cpc(result)
            cpc_scores.append(cpc)

            # CPC by category
            cat_scores = compute_cpc_by_category(result)
            for cat, score in cat_scores.items():
                cpc_category_scores[cat].append(score)

            # TS
            ts = compute_ts(result)
            ts_scores.append(ts)

            # Severity
            sev = result.get("severity", persona["clinical"]["severity"])
            severity_data[sev]["pcs"].append(pcs_mean)
            severity_data[sev]["cpc"].append(cpc)
            severity_data[sev]["ts"].append(ts)

        # Aggregate
        pcs_ci = bootstrap_ci(pcs_scores)
        cpc_ci = bootstrap_ci(cpc_scores)
        ts_ci = bootstrap_ci(ts_scores)

        # Per-turn PCS (pad to max length)
        max_turns = max(len(t) for t in per_turn_pcs) if per_turn_pcs else 0
        padded = [t + [t[-1]] * (max_turns - len(t)) if t else [] for t in per_turn_pcs]
        max_len = max(len(x) for x in padded) if padded else 0; padded_uniform = [x + [np.nan]*(max_len - len(x)) for x in padded]; mean_per_turn = np.nanmean(padded_uniform, axis=0).tolist() if max_len > 0 else []

        metrics = {
            "method": method,
            "n_dialogues": len(results),
            "overall": {
                "PCS": {"mean": float(np.mean(pcs_scores)), "std": float(np.std(pcs_scores)),
                        "ci_95": pcs_ci},
                "CPC": {"mean": float(np.mean(cpc_scores)), "std": float(np.std(cpc_scores)),
                        "ci_95": cpc_ci},
                "TS":  {"mean": float(np.mean(ts_scores)),  "std": float(np.std(ts_scores)),
                        "ci_95": ts_ci},
            },
            "severity_breakdown": {},
            "cpc_by_category": {cat: {"mean": float(np.mean(s)), "std": float(np.std(s))}
                               for cat, s in cpc_category_scores.items()},
            "per_turn_pcs": {"mean": mean_per_turn},
            "raw_scores": {"pcs": [float(x) for x in pcs_scores],
                          "cpc": [float(x) for x in cpc_scores],
                          "ts": [float(x) for x in ts_scores]},
        }

        for sev, scores in severity_data.items():
            metrics["severity_breakdown"][sev] = {
                "n": len(scores["pcs"]),
                "PCS": {"mean": float(np.mean(scores["pcs"])), "std": float(np.std(scores["pcs"]))},
                "CPC": {"mean": float(np.mean(scores["cpc"])), "std": float(np.std(scores["cpc"]))},
                "TS":  {"mean": float(np.mean(scores["ts"])),  "std": float(np.std(scores["ts"]))},
            }

        all_metrics[method] = metrics

        # Save individual
        with open(os.path.join(args.output_dir, f"{method}_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"  PCS={metrics['overall']['PCS']['mean']:.4f} "
              f"CPC={metrics['overall']['CPC']['mean']:.4f} "
              f"TS={metrics['overall']['TS']['mean']:.4f}")

    # Statistical comparisons (vs strategy_rl)
    if "strategy_rl" in all_metrics:
        ours = all_metrics["strategy_rl"]
        stat_tests = []
        for method, metrics in all_metrics.items():
            if method == "strategy_rl":
                continue
            for metric_name in ["pcs", "cpc", "ts"]:
                test = compute_stats(
                    ours["raw_scores"][metric_name],
                    metrics["raw_scores"][metric_name],
                    "strategy_rl", method
                )
                test["metric"] = metric_name.upper()
                stat_tests.append(test)

        with open(os.path.join(args.output_dir, "statistical_tests.json"), "w") as f:
            json.dump(stat_tests, f, indent=2)

    # Summary table
    print("\n" + "=" * 70)
    print(f"{'Method':<25} {'PCS':>10} {'CPC':>10} {'TS':>10}")
    print("-" * 55)
    for method in ["prompt_only", "finetuned", "token_rl", "cot_baseline",
                   "strategy_rl", "ablation_no_verifier", "ablation_no_state", "ablation_random"]:
        if method in all_metrics:
            m = all_metrics[method]["overall"]
            print(f"{method:<25} {m['PCS']['mean']:>10.4f} {m['CPC']['mean']:>10.4f} {m['TS']['mean']:>10.4f}")

    # Save combined
    with open(os.path.join(args.output_dir, "all_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    print(f"\nAll results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
