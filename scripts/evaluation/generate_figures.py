"""
generate_figures.py
Generate all figures for the paper from evaluation results.

Usage:
    python generate_figures.py --eval_dir results/evaluation_final/ --output_dir figures/
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

plt.rcParams.update({
    'font.size': 12, 'font.family': 'serif',
    'axes.labelsize': 14, 'axes.titlesize': 14,
    'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'legend.fontsize': 10, 'figure.dpi': 300,
})

METHOD_NAMES = {
    "prompt_only":                "Prompt-only",
    "finetuned":                  "Fine-tuned",
    "token_rl":                   "Token-level RL",
    "strategy_rl":                "Strategy RL (Llama)",
    "strategy_rl_claude":         "Strategy RL (Ours)",
    "ablation_no_verifier_claude": "−Verifier",
    "ablation_no_state_claude":    "−State",
    "ablation_random_claude":      "−StrategyRL (Random)",
}

METHOD_COLORS = {
    "prompt_only":                "#8B8B8B",
    "finetuned":                  "#5B9BD5",
    "token_rl":                   "#FFC000",
    "strategy_rl":                "#FFB3B3",
    "strategy_rl_claude":         "#E63946",
    "ablation_no_verifier_claude": "#C9C9C9",
    "ablation_no_state_claude":    "#A8A8A8",
    "ablation_random_claude":      "#787878",
}

MAIN_METHODS = [
    "prompt_only", "finetuned", "token_rl",
    "strategy_rl", "strategy_rl_claude",
]

ABLATION_METHODS = [
    "strategy_rl_claude",
    "ablation_no_verifier_claude",
    "ablation_no_state_claude",
    "ablation_random_claude",
]


def fig1_pcs_over_turns(all_metrics, output_dir):
    """Figure 1: PCS over dialogue turns (line plot)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for method in MAIN_METHODS:
        if method not in all_metrics:
            continue
        pcs = all_metrics[method].get("per_turn_pcs", {}).get("mean", [])
        if pcs:
            turns = range(1, len(pcs) + 1)
            lw = 2.5 if method == "strategy_rl_claude" else 1.8
            ls = "-" if method == "strategy_rl_claude" else "--"
            ax.plot(turns, pcs, label=METHOD_NAMES.get(method, method),
                    color=METHOD_COLORS.get(method, "gray"),
                    linewidth=lw, linestyle=ls)

    ax.set_xlabel("Dialogue Turn")
    ax.set_ylabel("Persona Consistency Score (PCS)")
    ax.set_title("PCS Trajectory Across Dialogue Turns")
    ax.legend(loc="lower left")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pcs_over_turns.pdf"))
    plt.savefig(os.path.join(output_dir, "pcs_over_turns.png"))
    plt.close()
    print("  ✓ pcs_over_turns")


def fig2_main_results_bar(all_metrics, output_dir):
    """Figure 2: Main results bar chart (PCS, CPC, TS)."""
    methods = [m for m in MAIN_METHODS if m in all_metrics]
    metrics_list = ["PCS", "CPC", "TS"]
    metric_labels = ["PCS\n(Persona Consistency)", "CPC\n(Cognitive Pattern Cov.)", "TS\n(Temporal Stability)"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, (metric, mlabel) in enumerate(zip(metrics_list, metric_labels)):
        means = [all_metrics[m]["overall"][metric]["mean"] for m in methods]
        cis = [all_metrics[m]["overall"][metric]["ci_95"] for m in methods]
        yerr_low = [m - ci[0] for m, ci in zip(means, cis)]
        yerr_high = [ci[1] - m for m, ci in zip(means, cis)]
        labels = [METHOD_NAMES.get(m, m) for m in methods]
        colors = [METHOD_COLORS.get(m, "gray") for m in methods]
        edgecolors = ["black" if m == "strategy_rl_claude" else "#555" for m in methods]
        lws = [1.5 if m == "strategy_rl_claude" else 0.5 for m in methods]

        bars = axes[i].bar(range(len(methods)), means,
                           yerr=[yerr_low, yerr_high], capsize=4,
                           color=colors, edgecolor=edgecolors, linewidth=lws)
        axes[i].set_title(mlabel)
        axes[i].set_xticks(range(len(methods)))
        axes[i].set_xticklabels(labels, rotation=35, ha="right")
        axes[i].set_ylim(0, 1.1)
        axes[i].grid(alpha=0.3, axis="y")

        # Annotate bars with values
        for bar, mean in zip(bars, means):
            axes[i].text(bar.get_x() + bar.get_width() / 2, mean + 0.02,
                         f"{mean:.3f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Main Results: Comparison Across Methods", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "main_results_bar.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(output_dir, "main_results_bar.png"), bbox_inches="tight")
    plt.close()
    print("  ✓ main_results_bar")


def fig3_severity_breakdown(all_metrics, output_dir):
    """Figure 3: PCS by severity level."""
    methods = [m for m in MAIN_METHODS if m in all_metrics]
    severities = ["mild", "moderate", "severe"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(severities))
    width = 0.15

    for i, method in enumerate(methods):
        breakdown = all_metrics[method].get("severity_breakdown", {})
        means = [breakdown.get(s, {}).get("PCS", {}).get("mean", 0) for s in severities]
        stds = [breakdown.get(s, {}).get("PCS", {}).get("std", 0) for s in severities]
        ax.bar(x + i * width, means, width, yerr=stds, capsize=3,
               label=METHOD_NAMES.get(method, method),
               color=METHOD_COLORS.get(method, "gray"), edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Severity Level")
    ax.set_ylabel("PCS")
    ax.set_title("PCS by Depression Severity")
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(["Mild", "Moderate", "Severe"])
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "severity_breakdown.pdf"))
    plt.savefig(os.path.join(output_dir, "severity_breakdown.png"))
    plt.close()
    print("  ✓ severity_breakdown")


def fig4_ablation(all_metrics, output_dir):
    """Figure 4: Ablation study bar chart."""
    methods = [m for m in ABLATION_METHODS if m in all_metrics]
    if len(methods) < 2:
        print("  ✗ ablation: not enough methods")
        return

    metrics_list = ["PCS", "CPC", "TS"]
    colors = ["#E63946", "#457B9D", "#2A9D8F"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(methods))
    width = 0.25

    for i, (metric, color) in enumerate(zip(metrics_list, colors)):
        means = [all_metrics[m]["overall"][metric]["mean"] for m in methods]
        bars = ax.bar(x + i * width, means, width, label=metric,
                      color=color, edgecolor="black", linewidth=0.5, alpha=0.85)
        for bar, mean in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + 0.01,
                    f"{mean:.3f}", ha="center", va="bottom", fontsize=8)

    labels = [METHOD_NAMES.get(m, m) for m in methods]
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study")
    ax.legend()
    ax.set_ylim(0, 1.15)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ablation.pdf"))
    plt.savefig(os.path.join(output_dir, "ablation.png"))
    plt.close()
    print("  ✓ ablation")


def fig5_cpc_categories(all_metrics, output_dir):
    """Figure 5: CPC by category (grouped bar)."""
    methods = [m for m in ["prompt_only", "finetuned", "strategy_rl_claude"] if m in all_metrics]
    categories = ["emotional", "cognitive", "behavioral", "somatic", "interpersonal", "resistance"]

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(categories))
    width = 0.25

    for i, method in enumerate(methods):
        cat_data = all_metrics[method].get("cpc_by_category", {})
        means = [cat_data.get(c, {}).get("mean", 0) for c in categories]
        ax.bar(x + i * width, means, width, label=METHOD_NAMES.get(method, method),
               color=METHOD_COLORS.get(method, "gray"), edgecolor="black", linewidth=0.5)

    ax.set_xticks(x + width)
    ax.set_xticklabels([c.capitalize() for c in categories])
    ax.set_ylabel("Coverage")
    ax.set_title("Cognitive Pattern Coverage by Category")
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cpc_categories.pdf"))
    plt.savefig(os.path.join(output_dir, "cpc_categories.png"))
    plt.close()
    print("  ✓ cpc_categories")


def fig6_pcs_cpc_scatter(all_metrics, output_dir):
    """Figure 6: PCS vs CPC scatter — tradeoff visualization."""
    fig, ax = plt.subplots(figsize=(7, 6))

    all_methods = list(all_metrics.keys())
    for method in all_methods:
        pcs = all_metrics[method]["overall"]["PCS"]["mean"]
        cpc = all_metrics[method]["overall"]["CPC"]["mean"]
        color = METHOD_COLORS.get(method, "gray")
        marker = "*" if method == "strategy_rl_claude" else "o"
        size = 200 if method == "strategy_rl_claude" else 100
        ax.scatter(pcs, cpc, color=color, marker=marker, s=size,
                   edgecolors="black", linewidth=0.8, zorder=3)
        ax.annotate(METHOD_NAMES.get(method, method),
                    (pcs, cpc), textcoords="offset points",
                    xytext=(6, 4), fontsize=9)

    ax.set_xlabel("PCS (Persona Consistency)")
    ax.set_ylabel("CPC (Cognitive Pattern Coverage)")
    ax.set_title("PCS–CPC Tradeoff Across Methods")
    ax.set_xlim(-0.05, 1.1)
    ax.set_ylim(-0.02, 0.4)
    ax.grid(alpha=0.3)

    # Ideal region annotation
    ax.annotate("Ideal region", xy=(0.95, 0.27), fontsize=9,
                color="green", style="italic")
    ax.axvline(x=0.9, color="green", linestyle=":", alpha=0.4)
    ax.axhline(y=0.2, color="green", linestyle=":", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pcs_cpc_scatter.pdf"))
    plt.savefig(os.path.join(output_dir, "pcs_cpc_scatter.png"))
    plt.close()
    print("  ✓ pcs_cpc_scatter")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=str, default="results/evaluation_final/")
    parser.add_argument("--output_dir", type=str, default="figures/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.eval_dir, "all_metrics.json")) as f:
        all_metrics = json.load(f)

    print(f"Methods found: {list(all_metrics.keys())}")
    print("Generating figures...")

    fig1_pcs_over_turns(all_metrics, args.output_dir)
    fig2_main_results_bar(all_metrics, args.output_dir)
    fig3_severity_breakdown(all_metrics, args.output_dir)
    fig4_ablation(all_metrics, args.output_dir)
    fig5_cpc_categories(all_metrics, args.output_dir)
    fig6_pcs_cpc_scatter(all_metrics, args.output_dir)

    print(f"\nAll figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()