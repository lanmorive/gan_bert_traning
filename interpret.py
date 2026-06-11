"""
Интерпретация: почему модель различает авторов.

Методы:
  1. Attention heatmap     — какие токены BERT считает важными
  2. Top tokens per class  — самые характерные слова каждого автора
  3. Embedding visualization — t-SNE проекция CLS-эмбеддингов

Запуск:
    python3 interpret.py --model bert        # нужен обученный чекпоинт
    python3 interpret.py --dummy             # без чекпоинта, только по данным
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent / "src"))

import csv
import re
import numpy as np

PLOTS_DIR = Path(__file__).parent / "plots"

from dataset import DATA_PATH, LABEL_ORDER, ID2LABEL, LABEL2ID


# ─── 1. Лексический анализ (без модели) ──────────────────────────────────────

STOPWORDS = {
    "и", "в", "на", "не", "я", "ты", "он", "мы", "вы", "они", "это",
    "что", "как", "так", "но", "а", "или", "уже", "ещё", "всё", "всё",
    "меня", "тебя", "его", "её", "нас", "вас", "их", "мне", "тебе",
    "мой", "твой", "свой", "все", "тот", "этот", "там", "тут", "тоже",
    "от", "до", "за", "по", "из", "со", "при", "об", "без", "под",
    "да", "нет", "ли", "бы", "же", "то", "ну", "вот", "когда", "если",
    "чтобы", "чем", "потому", "потом", "здесь", "где", "кто", "был",
    "была", "были", "быть", "есть", "буду", "будет", "будем",
}


def tokenize(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[а-яёА-ЯЁ]{3,}", text)]


def top_words_per_author(rows: list[dict], top_n: int = 15) -> dict[str, list]:
    """TF-IDF-like: слова часто у одного автора, редко у других."""
    from math import log

    # Частоты слов по авторам
    tf: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        for w in tokenize(r["text"]):
            if w not in STOPWORDS:
                tf[r["label"]][w] += 1

    # Количество авторов у которых встречается слово
    all_words = set(w for counts in tf.values() for w in counts)
    doc_freq  = defaultdict(int)
    for w in all_words:
        for label in LABEL_ORDER:
            if tf[label].get(w, 0) > 0:
                doc_freq[w] += 1

    n_labels = len(LABEL_ORDER)
    result   = {}
    for label in LABEL_ORDER:
        total = sum(tf[label].values()) or 1
        scores = {}
        for w, cnt in tf[label].items():
            tfidf = (cnt / total) * log(n_labels / (doc_freq[w] + 1))
            scores[w] = tfidf
        result[label] = sorted(scores.items(), key=lambda x: -x[1])[:top_n]

    return result


def print_top_words(rows: list[dict]) -> None:
    print("\n" + "═" * 60)
    print("  Характерные слова каждого автора (TF-IDF)")
    print("═" * 60)
    top = top_words_per_author(rows)
    for label in LABEL_ORDER:
        words = [w for w, _ in top[label]]
        print(f"\n  {label}")
        print(f"  {', '.join(words)}")


# ─── 2. Паттерны строф ────────────────────────────────────────────────────────

def strophe_stats(rows: list[dict]) -> None:
    """Средняя длина строфы, пунктуация, повторы строк."""
    print("\n" + "═" * 60)
    print("  Стилистические паттерны строф")
    print("═" * 60)
    print(f"  {'Автор':<28} {'строк':>5}  {'слов':>5}  {'повторы':>8}  {'?!':>4}")
    print("  " + "─" * 52)

    for label in LABEL_ORDER:
        author_rows = [r for r in rows if r["label"] == label]
        lines_per   = []
        words_per   = []
        repeat_rate = []
        exclaim     = 0

        for r in author_rows:
            lines = r["text"].splitlines()
            lines_per.append(len(lines))
            words_per.append(sum(len(l.split()) for l in lines))
            # Доля повторяющихся строк
            unique = len(set(l.lower().strip() for l in lines))
            repeat_rate.append(1 - unique / max(len(lines), 1))
            if re.search(r"[?!]", r["text"]):
                exclaim += 1

        exclaim_pct = exclaim / len(author_rows) * 100 if author_rows else 0
        print(f"  {label:<28} "
              f"{np.mean(lines_per):>5.1f}  "
              f"{np.mean(words_per):>5.1f}  "
              f"{np.mean(repeat_rate):>8.3f}  "
              f"{exclaim_pct:>3.0f}%")


# ─── 3. t-SNE эмбеддингов (нужна модель) ─────────────────────────────────────

def _extract_embeddings(encoder, rows, tokenizer, device, max_per_class=50):
    """Подвыборка max_per_class строф на класс → эмбеддинги."""
    import torch
    from torch.utils.data import DataLoader
    from dataset import LyricsDataset

    # стратифицированная подвыборка
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["label"]].append(r)
    sampled = []
    rng = np.random.default_rng(42)
    for label, items in by_class.items():
        idx = rng.choice(len(items), size=min(max_per_class, len(items)), replace=False)
        sampled.extend([items[i] for i in idx])

    ds = LyricsDataset(sampled, tokenizer, labeled=True)
    loader = DataLoader(ds, batch_size=32, shuffle=False)

    encoder.eval()
    embeddings, labels = [], []
    with torch.no_grad():
        for batch in loader:
            h = encoder(batch["input_ids"].to(device),
                        batch["attention_mask"].to(device))
            embeddings.append(h.cpu().numpy())
            labels.extend(batch["label"].tolist())

    return np.concatenate(embeddings), np.array(labels)


def plot_tsne(ratio: float = 1.0, seed: int = 42, max_per_class: int = 50) -> None:
    try:
        import torch
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
        from transformers import AutoTokenizer
        from models import BertEncoder, GanBertModel, CdGanBertModel
        from dataset import make_splits, MODEL_NAME
    except ImportError as e:
        print(f"  Пропускаем t-SNE: {e}")
        return

    device = "cpu"  # CPU достаточно для инференса подвыборки
    CHECKPOINTS = Path(__file__).parent / "checkpoints"

    configs = [
        ("bert",      f"bert_r{ratio}_s{seed}.pt"),
        ("ganbert",   f"ganbert_r{ratio}_s{seed}.pt"),
        ("cdganbert", f"cdganbert_r{ratio}_s{seed}.pt"),
    ]

    # проверяем наличие чекпоинтов
    available = [(name, CHECKPOINTS / fname)
                 for name, fname in configs
                 if (CHECKPOINTS / fname).exists()]
    if not available:
        print(f"  Чекпоинты не найдены для ratio={ratio} seed={seed}")
        return

    print(f"\n  t-SNE: ratio={ratio} seed={seed} max_per_class={max_per_class}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    _, _, test_rows = make_splits(labeled_ratio=1.0, seed=seed)

    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]
    n = len(available)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (model_name, ckpt_path) in zip(axes, available):
        print(f"    {model_name} ← {ckpt_path.name}")

        # загружаем энкодер из чекпоинта
        if model_name == "bert":
            from models import BertEncoder
            encoder = BertEncoder(MODEL_NAME).to(device)
            state = torch.load(ckpt_path, map_location=device)
            # чекпоинт BertBaseline содержит encoder.* и head.*
            enc_state = {k.replace("encoder.", "", 1): v
                         for k, v in state.items() if k.startswith("encoder.")}
            encoder.load_state_dict(enc_state)
        elif model_name == "ganbert":
            model = GanBertModel(MODEL_NAME).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            encoder = model.encoder
        else:
            model = CdGanBertModel(MODEL_NAME).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            encoder = model.encoder

        X, y = _extract_embeddings(encoder, test_rows, tokenizer, device, max_per_class)

        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X) // 4))
        X2   = tsne.fit_transform(X)

        for i, label in enumerate(LABEL_ORDER):
            mask = y == LABEL2ID[label]
            ax.scatter(X2[mask, 0], X2[mask, 1],
                       label=label, color=colors[i], alpha=0.7, s=30)

        ax.set_title(model_name, fontsize=13)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")

    fig.suptitle(f"t-SNE CLS-эмбеддингов  |  ratio={ratio}  seed={seed}", fontsize=14)
    fig.tight_layout()

    PLOTS_DIR.mkdir(exist_ok=True)
    path = PLOTS_DIR / f"tsne_r{ratio}_s{seed}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


# ─── 4. Примеры строф с характерными словами ─────────────────────────────────

def show_examples(rows: list[dict], n: int = 2) -> None:
    print("\n" + "═" * 60)
    print("  Примеры характерных строф (топ TF-IDF слова выделены)")
    print("═" * 60)
    top = top_words_per_author(rows)
    for label in LABEL_ORDER:
        top_words = {w for w, _ in top[label][:8]}
        author_rows = [r for r in rows if r["label"] == label]
        # Строфы где больше всего характерных слов
        scored = []
        for r in author_rows:
            words = set(tokenize(r["text"]))
            scored.append((len(words & top_words), r["text"]))
        scored.sort(reverse=True)
        print(f"\n  ── {label} ──")
        for _, text in scored[:n]:
            # Подсвечиваем характерные слова через CAPS
            def highlight(m):
                w = m.group(0)
                return w.upper() if w.lower() in top_words else w
            highlighted = re.sub(r"[а-яёА-ЯЁ]+", highlight, text)
            for line in highlighted.splitlines():
                print(f"    {line}")
            print()


# ─── 5. Визуализации (без модели) ────────────────────────────────────────────

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]
LABELS_RU = {
    "dora":                  "Дора",
    "grazhdanskaya_oborona": "Гр. Оборона",
    "dayte_tank":            "Дайте Танк",
    "morgenshtern":          "Моргенштерн",
    "monetochka":            "Монеточка",
    "kino":                  "Кино",
}


def plot_tfidf_bars(rows: list[dict]) -> None:
    """Горизонтальные бары топ-10 слов каждого автора."""
    import matplotlib.pyplot as plt

    top = top_words_per_author(rows, top_n=10)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for i, label in enumerate(LABEL_ORDER):
        words  = [w for w, _ in top[label]][::-1]
        scores = [s for _, s in top[label]][::-1]
        axes[i].barh(words, scores, color=COLORS[i], alpha=0.85)
        axes[i].set_title(LABELS_RU[label], fontsize=12, fontweight="bold")
        axes[i].set_xlabel("TF-IDF score", fontsize=9)
        axes[i].tick_params(labelsize=9)
        axes[i].grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Характерные слова каждого автора", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = PLOTS_DIR / "tfidf_words.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


def plot_style_radar(rows: list[dict]) -> None:
    """Радарный график стилистических признаков по авторам."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    features = ["строк/строфу", "слов/строфу", "повторы строк", "?! строфы", "уник. слова"]
    n_feat   = len(features)
    angles   = [2 * np.pi * i / n_feat for i in range(n_feat)] + [0]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    raw: dict[str, list[float]] = {}
    for label in LABEL_ORDER:
        author_rows = [r for r in rows if r["label"] == label]
        lines_list, words_list, rep_list, excl_list, uniq_list = [], [], [], [], []
        for r in author_rows:
            lines = r["text"].splitlines()
            words = tokenize(r["text"])
            lines_list.append(len(lines))
            words_list.append(len(words))
            unique = len(set(l.lower().strip() for l in lines))
            rep_list.append(1 - unique / max(len(lines), 1))
            excl_list.append(1 if re.search(r"[?!]", r["text"]) else 0)
            uniq_list.append(len(set(words)) / max(len(words), 1))
        raw[label] = [
            np.mean(lines_list),
            np.mean(words_list),
            np.mean(rep_list) * 10,   # масштабируем для читаемости
            np.mean(excl_list) * 5,
            np.mean(uniq_list) * 10,
        ]

    # Нормализуем 0–1 по каждому признаку
    arr = np.array([raw[l] for l in LABEL_ORDER])
    mn, mx = arr.min(0), arr.max(0)
    norm   = (arr - mn) / np.where(mx - mn > 0, mx - mn, 1)

    for i, label in enumerate(LABEL_ORDER):
        vals = list(norm[i]) + [norm[i][0]]
        ax.plot(angles, vals, color=COLORS[i], linewidth=2, label=LABELS_RU[label])
        ax.fill(angles, vals, color=COLORS[i], alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features, fontsize=10)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=7)
    ax.set_title("Стилистический профиль авторов", fontsize=13,
                 fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)

    fig.tight_layout()
    path = PLOTS_DIR / "style_radar.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


def plot_word_overlap(rows: list[dict]) -> None:
    """Тепловая карта: насколько авторы похожи по словарю (Jaccard)."""
    import matplotlib.pyplot as plt

    vocabs: dict[str, set] = {}
    for label in LABEL_ORDER:
        words = set()
        for r in rows:
            if r["label"] == label:
                words.update(w for w in tokenize(r["text"]) if w not in STOPWORDS)
        vocabs[label] = words

    n = len(LABEL_ORDER)
    matrix = np.zeros((n, n))
    for i, l1 in enumerate(LABEL_ORDER):
        for j, l2 in enumerate(LABEL_ORDER):
            inter = len(vocabs[l1] & vocabs[l2])
            union = len(vocabs[l1] | vocabs[l2])
            matrix[i, j] = inter / union if union else 0

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=0.5)
    plt.colorbar(im, ax=ax, label="Jaccard similarity")

    names = [LABELS_RU[l] for l in LABEL_ORDER]
    ax.set_xticks(range(n)); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(n)); ax.set_yticklabels(names, fontsize=10)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    fontsize=9, color="black" if matrix[i, j] < 0.35 else "white")

    ax.set_title("Схожесть словарей авторов (Jaccard)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = PLOTS_DIR / "vocab_overlap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Сохранён: {path}")


def plot_all(rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        print("matplotlib не установлен: pip install matplotlib")
        return

    PLOTS_DIR.mkdir(exist_ok=True)
    print("\nСтрою визуализации...")
    plot_tfidf_bars(rows)
    plot_style_radar(rows)
    plot_word_overlap(rows)
    print(f"Все графики → {PLOTS_DIR}/")


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsne",     action="store_true", help="t-SNE эмбеддингов из чекпоинтов")
    parser.add_argument("--ratio",    type=float, default=1.0, help="Доля разметки чекпоинта (0.1/0.25/0.5/1.0)")
    parser.add_argument("--seed",     type=int,   default=42,  help="Seed чекпоинта")
    parser.add_argument("--max-per-class", type=int, default=100, help="Строф на класс для t-SNE")
    parser.add_argument("--examples", action="store_true", help="Примеры строф с выделенными словами")
    parser.add_argument("--no-plots", action="store_true", help="Только текст, без графиков")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(DATA_PATH, encoding="utf-8")))
    print(f"Датасет: {len(rows)} строф, {len(LABEL_ORDER)} авторов")

    print_top_words(rows)
    strophe_stats(rows)

    if args.examples:
        show_examples(rows)

    if not args.no_plots:
        plot_all(rows)

    if args.tsne:
        plot_tsne(ratio=args.ratio, seed=args.seed, max_per_class=args.max_per_class)


if __name__ == "__main__":
    main()
