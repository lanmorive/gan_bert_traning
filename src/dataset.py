"""
Загрузка и подготовка датасета для экспериментов BERT / GAN-BERT / CDGAN-BERT.

Датасет: тексты русских песен, классификация по 6 авторам.

Схема разбивки:
    lyrics_raw.csv
        ├─ test  (20%, стратифицированный, фиксированный)
        └─ train (80%)
               ├─ labeled   L  (labeled_ratio × train, стратифицированный)
               └─ unlabeled U  (остаток train, метки скрыты)
"""

import csv
import random
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# ─── Константы ────────────────────────────────────────────────────────────────

DATA_PATH   = Path(__file__).parent.parent / "data" / "lyrics_raw.csv"
MODEL_NAME  = "DeepPavlov/rubert-base-cased"
MAX_LENGTH  = 128

LABEL_ORDER = [
    "grazhdanskaya_oborona",
    "kino",
    "dayte_tank",
    "dora",
    "monetochka",
    "morgenshtern",
]
NUM_CLASSES = len(LABEL_ORDER)
LABEL2ID    = {label: i for i, label in enumerate(LABEL_ORDER)}
ID2LABEL    = {i: label for i, label in enumerate(LABEL_ORDER)}

# ─── Загрузка сырых данных ────────────────────────────────────────────────────

def load_raw(path: Path = DATA_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Оставляем только строки с известными метками авторов
    rows = [r for r in rows if r["label"] in LABEL2ID]
    for r in rows:
        r["label"] = str(LABEL2ID[r["label"]])
    return rows


def _stratified_split(
    rows: list[dict],
    ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Стратифицированный сплит: возвращает (часть_ratio, остаток)."""
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)

    part_a, part_b = [], []
    for label_rows in by_label.values():
        shuffled = label_rows[:]
        rng.shuffle(shuffled)
        n = max(1, round(len(shuffled) * ratio))
        part_a.extend(shuffled[:n])
        part_b.extend(shuffled[n:])

    rng.shuffle(part_a)
    rng.shuffle(part_b)
    return part_a, part_b


def make_splits(
    labeled_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    path: Path = DATA_PATH,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Возвращает (labeled_train, unlabeled_train, test).

    labeled_ratio — доля размеченных от тренировочной части (0.1 / 0.25 / 0.5 / 1.0).
    """
    rows = load_raw(path)
    train_rows, test_rows = _stratified_split(rows, 1 - test_ratio, seed)
    labeled_rows, unlabeled_rows = _stratified_split(train_rows, labeled_ratio, seed + 1)
    return labeled_rows, unlabeled_rows, test_rows


# ─── PyTorch Dataset ──────────────────────────────────────────────────────────

class LyricsDataset(Dataset):
    """
    labeled=True  → возвращает метку автора (0..NUM_CLASSES-1)
    labeled=False → label = -1
    """

    def __init__(
        self,
        rows: list[dict],
        tokenizer: AutoTokenizer,
        max_length: int = MAX_LENGTH,
        labeled: bool = True,
    ):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.labeled    = labeled
        self.texts  = [r["text"] for r in rows]
        self.labels = [int(r["label"]) for r in rows] if labeled else [-1] * len(rows)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ─── Удобная фабрика DataLoader-ов ────────────────────────────────────────────

def get_loaders(
    labeled_ratio: float = 0.1,
    batch_size: int = 32,
    seed: int = 42,
    model_name: str = MODEL_NAME,
    max_length: int = MAX_LENGTH,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Возвращает (labeled_loader, unlabeled_loader, test_loader).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    labeled_rows, unlabeled_rows, test_rows = make_splits(
        labeled_ratio=labeled_ratio, seed=seed
    )

    labeled_ds   = LyricsDataset(labeled_rows,   tokenizer, max_length, labeled=True)
    # При ratio=100% unlabeled пустой — используем labeled как unlabeled
    unlabeled_src = unlabeled_rows if unlabeled_rows else labeled_rows
    unlabeled_ds  = LyricsDataset(unlabeled_src, tokenizer, max_length, labeled=False)
    test_ds       = LyricsDataset(test_rows,     tokenizer, max_length, labeled=True)

    g = torch.Generator()
    g.manual_seed(seed)

    labeled_loader = DataLoader(
        labeled_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, generator=g,
    )
    unlabeled_loader = DataLoader(
        unlabeled_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )

    return labeled_loader, unlabeled_loader, test_loader


# ─── Быстрая проверка ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    from collections import Counter

    for ratio in [0.1, 0.25, 0.5, 1.0]:
        labeled, unlabeled, test = make_splits(labeled_ratio=ratio, seed=42)
        lc = Counter(r["label"] for r in labeled)
        print(f"\nlabeled_ratio={ratio:.0%}")
        print(f"  labeled={len(labeled):5d}  unlabeled={len(unlabeled):5d}  test={len(test):5d}")
        print(f"  per class: {dict(lc)}")
