"""
Визуализация результатов эксперимента.

Запуск:
    python3 visualize.py

Создаёт в plots/:
    epoch_curves.png   — macro F1 по эпохам, mean±std по 3 seed, 4 subplot по ratio
    f1_vs_ratio.png    — итоговый macro F1 vs доля разметки
    bar_per_ratio.png  — столбчатая диаграмма по ratio
    gain_over_bert.png — прирост GAN-методов над BERT baseline
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Пути ─────────────────────────────────────────────────────────────────────

ROOT           = Path(__file__).parent
RESULTS        = ROOT / "results.csv"
RESULTS_EPOCHS = ROOT / "results_epochs.csv"
PLOTS          = ROOT / "plots"

# ─── Константы ────────────────────────────────────────────────────────────────

MODELS = ["bert", "ganbert", "cdganbert"]
RATIOS = [0.1, 0.25, 0.5, 1.0]
SEEDS  = [42, 123, 456]

LABELS = {"bert": "BERT", "ganbert": "GAN-BERT", "cdganbert": "CDGAN-BERT"}
COLORS = {"bert": "#4C72B0", "ganbert": "#DD8452", "cdganbert": "#55A868"}


# ─── Загрузка ─────────────────────────────────────────────────────────────────

def load_results() -> dict:
    """(model, ratio) → [f1_seed1, f1_seed2, f1_seed3]"""
    data = defaultdict(list)
    with open(RESULTS) as f:
        for row in csv.DictReader(f):
            key = (row["model"], float(row["labeled_ratio"]))
            data[key].append(float(row["macro_f1"]))
    return data


def load_epochs() -> dict:
    """(model, ratio, seed) → [(epoch, f1), ...]  отсортировано по epoch"""
    data = defaultdict(list)
    with open(RESULTS_EPOCHS) as f:
        for row in csv.DictReader(f):
            key = (row["model"], float(row["labeled_ratio"]), int(row["seed"]))
            data[key].append((int(row["epoch"]), float(row["macro_f1"])))
    for key in data:
        data[key].sort()
    return data


# ─── График 1: кривые по эпохам ───────────────────────────────────────────────

def plot_epoch_curves(epochs_data: dict) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)

    for ax, ratio in zip(axes, RATIOS):
        for model in MODELS:
            curves = []
            for seed in SEEDS:
                key = (model, ratio, seed)
                if key not in epochs_data:
                    continue
                curves.append([f for _, f in epochs_data[key]])

            if not curves:
                continue

            # выравниваем по минимальной длине среди seed
            min_len = min(len(c) for c in curves)
            arr  = np.array([c[:min_len] for c in curves])   # [n_seeds, epochs]
            mean = arr.mean(axis=0)
            std  = arr.std(axis=0)
            xs   = np.arange(1, min_len + 1)

            ax.plot(xs, mean, label=LABELS[model],
                    color=COLORS[model], linewidth=2)
            ax.fill_between(xs, mean - std, mean + std,
                            alpha=0.15, color=COLORS[model])

            # отмечаем пик
            peak_ep = int(np.argmax(mean)) + 1
            peak_f1 = mean.max()
            ax.axvline(peak_ep, color=COLORS[model],
                       linestyle=":", linewidth=1, alpha=0.5)

        ax.set_title(f"{ratio:.0%} labeled", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_ylim(0, 1)
        if ax is axes[0]:
            ax.set_ylabel("Macro F1", fontsize=11)
        ax.legend(fontsize=9)

    fig.suptitle("Macro F1 по эпохам  (mean ± std по 3 seed)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "epoch_curves.png")


# ─── График 2: итоговый F1 vs ratio ──────────────────────────────────────────

def plot_f1_vs_ratio(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for model in MODELS:
        xs, means, stds = [], [], []
        for ratio in RATIOS:
            vals = results.get((model, ratio), [])
            if not vals:
                continue
            xs.append(ratio * 100)
            means.append(np.mean(vals))
            stds.append(np.std(vals))

        xs = np.array(xs)
        means = np.array(means)
        stds  = np.array(stds)

        ax.plot(xs, means, marker="o", label=LABELS[model],
                color=COLORS[model], linewidth=2, markersize=7)
        ax.fill_between(xs, means - stds, means + stds,
                        alpha=0.12, color=COLORS[model])

    ax.set_xlabel("Labeled data (%)", fontsize=12)
    ax.set_ylabel("Macro F1", fontsize=12)
    ax.set_title("Итоговый Macro F1 vs доля разметки",
                 fontsize=13, fontweight="bold")
    ax.set_xticks([r * 100 for r in RATIOS])
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    _save(fig, "f1_vs_ratio.png")


# ─── График 3: столбцы по ratio ───────────────────────────────────────────────

def plot_bar_per_ratio(results: dict) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)

    for ax, ratio in zip(axes, RATIOS):
        x = np.arange(len(MODELS))
        for i, model in enumerate(MODELS):
            vals = results.get((model, ratio), [])
            m = np.mean(vals) if vals else 0.0
            s = np.std(vals)  if vals else 0.0
            bar = ax.bar(x[i], m, yerr=s, capsize=5,
                         color=COLORS[model], width=0.5, alpha=0.85)
            if m > 0:
                ax.text(x[i], m + s + 0.015, f"{m:.3f}",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_title(f"{ratio:.0%} labeled", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=15, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        if ax is axes[0]:
            ax.set_ylabel("Macro F1", fontsize=11)

    fig.suptitle("Сравнение моделей по доле разметки",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "bar_per_ratio.png")


# ─── График 4: прирост над BERT ───────────────────────────────────────────────

def plot_gain_over_bert(results: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))

    for model in ["ganbert", "cdganbert"]:
        xs, gains = [], []
        for ratio in RATIOS:
            bert_vals  = results.get(("bert",  ratio), [])
            model_vals = results.get((model,   ratio), [])
            if not bert_vals or not model_vals:
                continue
            xs.append(ratio * 100)
            gains.append(np.mean(model_vals) - np.mean(bert_vals))

        ax.plot(xs, gains, marker="o", label=LABELS[model],
                color=COLORS[model], linewidth=2, markersize=7)

        # подписи значений
        for x, g in zip(xs, gains):
            ax.annotate(f"{g:+.3f}", (x, g),
                        textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=9, color=COLORS[model])

    ax.axhline(0, color=COLORS["bert"], linestyle="--",
               linewidth=1.5, label="BERT baseline (Δ=0)")
    ax.set_xlabel("Labeled data (%)", fontsize=12)
    ax.set_ylabel("ΔMacro F1 vs BERT", fontsize=12)
    ax.set_title("Прирост над BERT baseline",
                 fontsize=13, fontweight="bold")
    ax.set_xticks([r * 100 for r in RATIOS])
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    _save(fig, "gain_over_bert.png")


# ─── Вспомогательные ──────────────────────────────────────────────────────────

def _save(fig, name: str) -> None:
    path = PLOTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    PLOTS.mkdir(exist_ok=True)

    if not RESULTS.exists():
        print(f"Не найден {RESULTS}")
        return
    if not RESULTS_EPOCHS.exists():
        print(f"Не найден {RESULTS_EPOCHS}")
        return

    results      = load_results()
    epochs_data  = load_epochs()

    print("Строю графики...")
    plot_epoch_curves(epochs_data)
    plot_f1_vs_ratio(results)
    plot_bar_per_ratio(results)
    plot_gain_over_bert(results)
    print(f"\nГотово → {PLOTS}/")


if __name__ == "__main__":
    main()
