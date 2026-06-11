"""
Обучение BERT baseline (без GAN).

Только размеченные примеры → CrossEntropy → классификатор поверх CLS.
"""

import copy
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from dataset import get_loaders, NUM_CLASSES, MODEL_NAME
from models import BertBaseline
from metrics import evaluate


def train_bert(
    labeled_ratio: float = 0.1,
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 2e-5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    model_name: str = MODEL_NAME,
    pretrained: bool = True,
    save_path: Path | None = None,
    epoch_callback=None,

) -> dict:
    torch.manual_seed(seed)

    labeled_loader, _, test_loader = get_loaders(
        labeled_ratio=labeled_ratio,
        batch_size=batch_size,
        seed=seed,
        model_name=model_name,
    )

    model = BertBaseline(model_name=model_name, pretrained=pretrained).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(labeled_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )
    criterion = nn.CrossEntropyLoss()

    best_f1, best_state = 0.0, None

    epoch_bar = tqdm(range(1, epochs + 1), desc="[BERT]", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        total_loss = 0.0
        for batch in labeled_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(labeled_loader)
        metrics  = evaluate(model, test_loader, device, mode="bert")
        metrics["loss"] = round(avg_loss, 4)
        epoch_bar.set_postfix(loss=f"{avg_loss:.4f}", f1=f"{metrics['macro_f1']:.4f}",
                              acc=f"{metrics['accuracy']:.4f}")

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

        if epoch_callback:
            epoch_callback(epoch, metrics)

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return evaluate(model, test_loader, device, mode="bert")
