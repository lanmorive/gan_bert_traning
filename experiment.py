"""
Полный эксперимент: 3 модели × 4 доли разметки × 3 seed = 36 запусков.

Запуск:
    python3 experiment.py                    # все 36 запусков
    python3 experiment.py --model bert       # только BERT baseline
    python3 experiment.py --ratio 0.1 0.25  # только выбранные доли

Результаты пишутся в results.csv после каждого запуска (инкрементально).
"""

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch

MODELS  = ["bert", "ganbert", "cdganbert"]
RATIOS  = [0.1, 0.25, 0.5, 1.0]
SEEDS   = [42, 123, 456]
RESULTS        = Path(__file__).parent / "results.csv"
RESULTS_EPOCHS = Path(__file__).parent / "results_epochs.csv"
CHECKPOINTS    = Path(__file__).parent / "checkpoints"

FIELDNAMES        = ["model", "labeled_ratio", "seed", "macro_f1", "weighted_f1", "accuracy", "time_sec"]
FIELDNAMES_EPOCHS = ["model", "labeled_ratio", "seed", "epoch", "macro_f1", "weighted_f1", "accuracy", "loss", "loss_D", "loss_G"]


def already_done(model: str, ratio: float, seed: int) -> bool:
    if not RESULTS.exists():
        return False
    with open(RESULTS) as f:
        for row in csv.DictReader(f):
            if (row["model"] == model
                    and abs(float(row["labeled_ratio"]) - ratio) < 1e-6
                    and int(row["seed"]) == seed):
                return True
    return False


def write_row(row: dict) -> None:
    write_header = not RESULTS.exists()
    with open(RESULTS, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_epoch_row(row: dict) -> None:
    write_header = not RESULTS_EPOCHS.exists()
    with open(RESULTS_EPOCHS, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES_EPOCHS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


DEFAULT_EPOCHS = {"bert": 20, "ganbert": 20, "cdganbert": 20}


def run_one(model_name: str, ratio: float, seed: int, device: str, epochs: int | None) -> dict:
    n = epochs or DEFAULT_EPOCHS[model_name]

    def epoch_callback(epoch: int, metrics: dict) -> None:
        write_epoch_row({
            "model": model_name, "labeled_ratio": ratio, "seed": seed, "epoch": epoch,
            **metrics,
        })

    save_path = CHECKPOINTS / f"{model_name}_r{ratio}_s{seed}.pt"

    if model_name == "bert":
        from train_bert import train_bert
        return train_bert(labeled_ratio=ratio, seed=seed, epochs=n, device=device,
                          save_path=save_path, epoch_callback=epoch_callback)

    elif model_name == "ganbert":
        from train_ganbert import train_ganbert
        return train_ganbert(labeled_ratio=ratio, seed=seed, epochs=n, device=device,
                             save_path=save_path, epoch_callback=epoch_callback)

    elif model_name == "cdganbert":
        from train_cdganbert import train_cdganbert
        return train_cdganbert(labeled_ratio=ratio, seed=seed, epochs=n, device=device,
                               save_path=save_path, epoch_callback=epoch_callback)

    raise ValueError(f"Неизвестная модель: {model_name}")


def print_summary() -> None:
    if not RESULTS.exists():
        print("results.csv не найден")
        return

    with open(RESULTS) as f:
        rows = list(csv.DictReader(f))

    # Агрегируем по (model, ratio): среднее macro_f1 по 3 seed
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        key = (r["model"], float(r["labeled_ratio"]))
        agg[key].append(float(r["macro_f1"]))

    print(f"\n{'Модель':<14} {'Доля':>6}  {'macro F1 (mean±std)':>22}")
    print("─" * 46)
    for ratio in RATIOS:
        for model in MODELS:
            vals = agg.get((model, ratio), [])
            if vals:
                mean = sum(vals) / len(vals)
                std  = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
                print(f"{model:<14} {ratio:>6.0%}  {mean:.4f} ± {std:.4f}")
        print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",  nargs="+", default=MODELS,
                        choices=MODELS, help="Модели для запуска")
    parser.add_argument("--ratio",  nargs="+", default=RATIOS,
                        type=float, help="Доли разметки")
    parser.add_argument("--seeds",  nargs="+", default=SEEDS,
                        type=int,   help="Random seeds")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Эпох на каждый запуск (по умолчанию: 30 для bert, 50 для gan-моделей)")
    parser.add_argument("--summary", action="store_true",
                        help="Показать итоговую таблицу и выйти")
    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    total = len(args.model) * len(args.ratio) * len(args.seeds)
    done  = 0

    for model_name in args.model:
        for ratio in args.ratio:
            for seed in args.seeds:
                done += 1
                tag = f"[{done:02d}/{total}] {model_name} ratio={ratio:.0%} seed={seed}"

                if already_done(model_name, ratio, seed):
                    print(f"{tag}  → пропускаем (уже есть)")
                    continue

                print(f"\n{'═'*60}")
                print(f"{tag}")
                print(f"{'═'*60}")

                t0 = time.time()
                try:
                    metrics = run_one(model_name, ratio, seed, device, args.epochs)
                except Exception as e:
                    print(f"  ОШИБКА: {e}")
                    continue
                elapsed = round(time.time() - t0, 1)

                row = {
                    "model":         model_name,
                    "labeled_ratio": ratio,
                    "seed":          seed,
                    "macro_f1":      metrics["macro_f1"],
                    "weighted_f1":   metrics["weighted_f1"],
                    "accuracy":      metrics["accuracy"],
                    "time_sec":      elapsed,
                }
                write_row(row)
                print(f"  ✓ macro_f1={metrics['macro_f1']:.4f}  "
                      f"acc={metrics['accuracy']:.4f}  time={elapsed}s")

    print("\n" + "═" * 60)
    print_summary()


if __name__ == "__main__":
    main()
