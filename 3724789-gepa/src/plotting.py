"""Non-interactive comparison charts for completed AIME experiments."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cross_model_eval import MODELS, PROMPTS


def _labels(results):
    return [f"{row['strategy']}\n{row['model'].split('/')[0]} / seed {row['seed']}" for row in results]


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_comparison(results, path):
    fig, ax = plt.subplots(figsize=(14, 5))
    positions = np.arange(len(results))
    for split, offset, color in (("train", -0.2, "#4C78A8"), ("test", 0.2, "#F58518")):
        values = [100 * row["evaluation"][split]["accuracy"] for row in results]
        bars = ax.bar(positions + offset, values, width=0.38, color=color, label=split.title())
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_xticks(positions, _labels(results))
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("AIME train (45 problems) vs unseen test (30 problems)")
    ax.legend()
    _save(fig, path)


def plot_cost_time_vs_accuracy(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    accuracy = [100 * row["evaluation"]["test"]["accuracy"] for row in results]
    for ax, key, label in (
        (axes[0], "api_cost_usd", "API cost (USD)"),
        (axes[1], "elapsed_sec", "Total elapsed time (s)"),
    ):
        values = [row[key] for row in results]
        for x, y, short_label in zip(values, accuracy, _labels(results)):
            ax.scatter(x, y, color="#4C78A8")
            ax.annotate(short_label.replace("\n", " "), (x, y), xytext=(4, 4),
                        textcoords="offset points", fontsize=8)
        ax.set_xlabel(label)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.25)
    _save(fig, path)


def plot_error_breakdown(results, path):
    fig, ax = plt.subplots(figsize=(14, 5))
    positions = np.arange(len(results))
    bottom = np.zeros(len(results))
    for category, color in (("correct", "#54A24B"), ("wrong_answer", "#E45756"), ("format_error", "#F2CF5B")):
        counts = np.array([
            sum(item["error_type"] == category for item in row["evaluation"]["test"]["records"])
            for row in results
        ])
        ax.bar(positions, counts, bottom=bottom, color=color, label=category.replace("_", " "))
        bottom += counts
    ax.set_xticks(positions, _labels(results))
    ax.set_ylabel("Test problems")
    for position, total, row in zip(positions, bottom, results):
        rate = 100 * row["evaluation"]["test"]["exact_format_rate"]
        ax.text(position, total + 0.5, f"{rate:.1f}%", ha="center", fontsize=8)
    ax.set_ylim(0, max(bottom) * 1.18)
    ax.set_title("Unseen AIME test-set error breakdown (exact format rate above each bar)")
    ax.legend()
    _save(fig, path)


def plot_cross_model_transfer(transfer, path):
    values = np.array([
        [100 * transfer[model][prompt]["accuracy"] if prompt in transfer[model] else np.nan
         for prompt in PROMPTS]
        for model in MODELS
    ])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    chart = ax.imshow(values, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(3), ["Baseline", "Best GEPA Qwen", "Best GEPA DeepSeek"])
    ax.set_yticks(range(2), ["Qwen", "DeepSeek"])
    for i, model in enumerate(MODELS):
        for j, prompt in enumerate(PROMPTS):
            cell = transfer[model].get(prompt)
            label = f"{values[i, j]:.1f}%\n({cell['correct']}/30)" if cell else "Pending"
            ax.text(j, i, label, ha="center", va="center", color="white" if values[i, j] > 50 else "black")
    fig.colorbar(chart, ax=ax, label="Test accuracy (%)")
    ax.set_title("Cross-model transfer on the same 30 AIME problems")
    _save(fig, path)


def plot_budget_progression(checkpoint, path):
    results = checkpoint["experiments"]
    cumulative = [0.0] + [row["cumulative_spent_usd"] for row in results]
    labels = ["Start"] + [row["id"].replace("gepa_", "") for row in results]
    cumulative.append(checkpoint["spent_usd"])
    labels.append("Current total")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(range(len(cumulative)), cumulative, marker="o", color="#4C78A8")
    ax.axhline(checkpoint["max_budget_usd"], color="#E45756", linestyle="--", label="Hard budget")
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_ylabel("Cumulative charged USD")
    ax.legend()
    _save(fig, path)


def plot_provider_costs(checkpoint, path):
    models = checkpoint["model_breakdown"]
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(MODELS)
    actual = [models[name]["cost_usd"] for name in names]
    uncertain = [max(0, models[name]["budget_charged_usd"] - amount)
                 for name, amount in zip(names, actual)]
    labels = ["Qwen", "DeepSeek"]
    ax.bar(labels, actual, color="#4C78A8", label="Known usage")
    ax.bar(labels, uncertain, bottom=actual, color="#F58518", label="Uncertain charges")
    ax.set_ylabel("API cost (USD)")
    ax.set_title("OpenRouter model cost breakdown")
    ax.legend()
    _save(fig, path)


def plot_seed_stability(results, path):
    rows = {row["id"]: row for row in results}
    ids = ("gepa_medium_deepseek", "gepa_medium_deepseek_seed42")
    if not all(key in rows for key in ids):
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["seed 0", "seed 42"], [100 * rows[key]["evaluation"]["test"]["accuracy"] for key in ids],
                  color=["#4C78A8", "#F58518"])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("DeepSeek GEPA medium seed stability")
    _save(fig, path)


def generate_charts(results, directory, *, checkpoint):
    directory = Path(directory)
    if results:
        plot_accuracy_comparison(results, directory / "accuracy_comparison.png")
        plot_cost_time_vs_accuracy(results, directory / "cost_time_vs_accuracy.png")
        plot_error_breakdown(results, directory / "error_breakdown.png")
        plot_seed_stability(results, directory / "seed_stability.png")
    plot_budget_progression(checkpoint, directory / "budget_progression.png")
    plot_provider_costs(checkpoint, directory / "provider_costs.png")
    matrix = checkpoint["transfer_matrix"]
    if any(matrix.values()):
        plot_cross_model_transfer(matrix, directory / "cross_model_transfer.png")
