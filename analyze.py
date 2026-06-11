"""
Анализ результатов эксперимента.

Запуск:
    python3 analyze.py              # таблица + все графики → plots/
    python3 analyze.py --no-plots   # только таблица в терминале
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS        = Path(__file__).parent / "results.csv"
RESULTS_EPOCHS = Path(__file__).parent / "results_epochs.csv"
PLOTS          = Path(__file__).parent / "plots"

MODELS  = ["bert", "ganbert", "cdganbert"]
RATIOS  = [0.1, 0.25, 0.5, 1.0]
LABELS  = {"bert": "BERT", "ganbert": "GAN-BERT", "cdganbert": "CDGAN-BERT"}
COLORS  = {"bert": "#4C72B0", "ganbert": "#DD8452", "cdganbert": "#55A868"}


# ─── Загрузка ─────────────────────────────────────────────────────────────────

def load_results() -> dict:
    """
    Возвращает dict: (model, ratio) → list of macro_f1 values (по seed-ам).
    """
    if not RESULTS.exists():
        raise FileNotFoundError(f"Файл {RESULTS} не найден. Сначала запустите experiment.py")

    data = defaultdict(list)
    with open(RESULTS) as f:
        for row in csv.DictReader(f):
            key = (row["model"], float(row["labeled_ratio"]))
            data[key].append(float(row["macro_f1"]))
    return data


def agg(vals: list) -> tuple[float, float]:
    """Среднее и стандартное отклонение."""
    a = np.mean(vals)
    s = np.std(vals)
    return float(a), float(s)


# ─── Таблица ──────────────────────────────────────────────────────────────────

def print_table(data: dict) -> None:
    header = f"{'Модель':<14}" + "".join(f"  {r:.0%}  " for r in RATIOS)
    print("\n" + "═" * len(header))
    print("  Macro F1 (mean ± std по 3 seed)")
    print("═" * len(header))
    print(header)
    print("─" * len(header))

    for model in MODELS:
        row = f"{LABELS[model]:<14}"
        for ratio in RATIOS:
            vals = data.get((model, ratio), [])
            if vals:
                m, s = agg(vals)
                row += f"  {m:.3f}±{s:.3f}"
            else:
                row += "     —    "
        print(row)

    print("═" * len(header))

    # Лучшая модель по каждому ratio
    print("\n  Лучшая модель по Macro F1:")
    for ratio in RATIOS:
        best_model, best_mean = None, -1.0
        for model in MODELS:
            vals = data.get((model, ratio), [])
            if vals:
                m, _ = agg(vals)
                if m > best_mean:
                    best_mean, best_model = m, model
        if best_model:
            print(f"    {ratio:.0%} → {LABELS[best_model]:<12}  F1={best_mean:.4f}")
    print()


# ─── Графики ──────────────────────────────────────────────────────────────────

def plot_f1_vs_ratio(data: dict) -> None:
    """Линейный график: Macro F1 vs доля разметки для каждой модели."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    for model in MODELS:
        means, stds, xs = [], [], []
        for ratio in RATIOS:
            vals = data.get((model, ratio), [])
            if vals:
                m, s = agg(vals)
                means.append(m)
                stds.append(s)
                xs.append(ratio * 100)

        xs    = np.array(xs)
        means = np.array(means)
        stds  = np.array(stds)

        ax.plot(xs, means, marker="o", label=LABELS[model],
                color=COLORS[model], linewidth=2, markersize=6)
        ax.fill_between(xs, means - stds, means + stds,
                        alpha=0.15, color=COLORS[model])

    ax.set_xlabel("Labeled data (%)", fontsize=12)
    ax.set_ylabel("Macro F1", fontsize=12)
    ax.set_title("Macro F1 vs Labeled Data Ratio", fontsize=13, fontweight="bold")
    ax.set_xticks([r * 100 for r in RATIOS])
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_ylim(0, 1)

    path = PLOTS / "f1_vs_ratio.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


def plot_bar_per_ratio(data: dict) -> None:
    """Столбчатая диаграмма: сравнение моделей при каждом ratio."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(14, 5), sharey=True)

    for ax, ratio in zip(axes, RATIOS):
        means, stds, colors = [], [], []
        for model in MODELS:
            vals = data.get((model, ratio), [])
            m, s = agg(vals) if vals else (0.0, 0.0)
            means.append(m)
            stds.append(s)
            colors.append(COLORS[model])

        x = np.arange(len(MODELS))
        bars = ax.bar(x, means, yerr=stds, capsize=4,
                      color=colors, width=0.5, alpha=0.85)

        # Значения над столбцами
        for bar, m in zip(bars, means):
            if m > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{m:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_title(f"{ratio:.0%} labeled", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[m] for m in MODELS], rotation=15, fontsize=9)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        if ax == axes[0]:
            ax.set_ylabel("Macro F1", fontsize=11)

    fig.suptitle("Model Comparison by Labeled Data Ratio", fontsize=13, fontweight="bold")
    fig.tight_layout()

    path = PLOTS / "bar_per_ratio.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


def plot_gain_over_bert(data: dict) -> None:
    """
    График прироста Macro F1 относительно BERT baseline.
    Показывает насколько GAN-методы лучше/хуже простого файн-тюнинга.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    for model in ["ganbert", "cdganbert"]:
        gains, xs = [], []
        for ratio in RATIOS:
            bert_vals  = data.get(("bert",  ratio), [])
            model_vals = data.get((model,   ratio), [])
            if bert_vals and model_vals:
                gain = np.mean(model_vals) - np.mean(bert_vals)
                gains.append(gain)
                xs.append(ratio * 100)

        ax.plot(xs, gains, marker="o", label=LABELS[model],
                color=COLORS[model], linewidth=2, markersize=6)

    ax.axhline(0, color=COLORS["bert"], linestyle="--", linewidth=1.5,
               label="BERT baseline (Δ=0)")
    ax.set_xlabel("Labeled data (%)", fontsize=12)
    ax.set_ylabel("ΔMacro F1 vs BERT", fontsize=12)
    ax.set_title("Gain over BERT Baseline", fontsize=13, fontweight="bold")
    ax.set_xticks([r * 100 for r in RATIOS])
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    path = PLOTS / "gain_over_bert.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


def load_epochs() -> dict:
    """
    Возвращает dict: (model, ratio, seed) → list of (epoch, macro_f1).
    """
    if not RESULTS_EPOCHS.exists():
        return {}
    data = defaultdict(list)
    with open(RESULTS_EPOCHS) as f:
        for row in csv.DictReader(f):
            key = (row["model"], float(row["labeled_ratio"]), int(row["seed"]))
            data[key].append((int(row["epoch"]), float(row["macro_f1"])))
    return data


def plot_epoch_curves(epochs_data: dict) -> None:
    """
    Усреднённые по seed кривые macro_f1 по эпохам — по одному subplot на ratio.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), sharey=True)

    for ax, ratio in zip(axes, RATIOS):
        for model in MODELS:
            # собираем кривые по всем seed
            curves = []
            seeds_present = [s for s in [42, 123, 456]
                             if (model, ratio, s) in epochs_data]
            for s in seeds_present:
                ep_f1 = sorted(epochs_data[(model, ratio, s)])
                curves.append([f for _, f in ep_f1])

            if not curves:
                continue

            # выравниваем длины (берём минимальную)
            min_len = min(len(c) for c in curves)
            arr = np.array([c[:min_len] for c in curves])
            mean = arr.mean(axis=0)
            std  = arr.std(axis=0)
            xs   = np.arange(1, min_len + 1)

            ax.plot(xs, mean, label=LABELS[model],
                    color=COLORS[model], linewidth=2)
            ax.fill_between(xs, mean - std, mean + std,
                            alpha=0.15, color=COLORS[model])

        ax.set_title(f"{ratio:.0%} labeled", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.set_ylim(0, 1)
        if ax == axes[0]:
            ax.set_ylabel("Macro F1", fontsize=11)
        ax.legend(fontsize=8)

    fig.suptitle("Macro F1 по эпохам (mean ± std по 3 seed)", fontsize=13, fontweight="bold")
    fig.tight_layout()

    path = PLOTS / "epoch_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plots", action="store_true",
                        help="Только таблица, без графиков")
    args = parser.parse_args()

    data = load_results()
    print_table(data)

    if args.no_plots:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")   # без GUI — сохраняет в файл
    except ImportError:
        print("matplotlib не установлен: pip install matplotlib")
        return

    PLOTS.mkdir(exist_ok=True)
    print("Строю графики...")
    plot_f1_vs_ratio(data)
    plot_bar_per_ratio(data)
    plot_gain_over_bert(data)

    epochs_data = load_epochs()
    if epochs_data:
        plot_epoch_curves(epochs_data)
    else:
        print("  results_epochs.csv не найден — пропускаем кривые по эпохам")

    print(f"\nВсе графики → {PLOTS}/")


if __name__ == "__main__":
    main()
