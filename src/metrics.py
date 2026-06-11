"""
Вычисление метрик на тестовой выборке.
Поддерживает BERT baseline, GAN-BERT и CDGAN-BERT.
"""

import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score


@torch.no_grad()
def evaluate(model, test_loader, device: str, mode: str = "bert") -> dict:
    """
    mode: "bert" | "ganbert" | "cdganbert"
    Возвращает dict с macro_f1, weighted_f1, accuracy.
    """
    model.eval()
    all_preds, all_labels = [], []

    for batch in test_loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].cpu()

        if mode == "bert":
            logits = model(input_ids, attention_mask)
            preds  = logits.argmax(dim=-1).cpu()

        elif mode == "ganbert":
            h      = model.encoder(input_ids, attention_mask)
            logits = model.discriminator(h)
            # Последний класс = фейк, берём только реальные k классов
            preds  = logits[:, :-1].argmax(dim=-1).cpu()

        elif mode == "cdganbert":
            h      = model.encoder(input_ids, attention_mask)
            logits = model.d_classifier(h)
            preds  = logits.argmax(dim=-1).cpu()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    macro_f1    = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    accuracy    = accuracy_score(all_labels, all_preds)

    return {
        "macro_f1":    round(macro_f1,    4),
        "weighted_f1": round(weighted_f1, 4),
        "accuracy":    round(accuracy,    4),
    }
