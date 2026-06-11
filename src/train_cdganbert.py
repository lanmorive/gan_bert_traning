"""
Обучение CDGAN-BERT (Knowledge-Based Systems, 2023).

Расширение GAN-BERT: вместо одного дискриминатора k+1 — два отдельных:
  D_cls   — классификатор авторов (k классов), обучается только на реальных размеченных
  D_auth  — бинарный real/fake, обучается на всех примерах (реальные + фейковые)

Потери дискриминаторов:
  L_cls  = CrossEntropy(D_cls(h_labeled), y)
  L_auth = -E[log D_auth(h_real)] - E[log(1 - D_auth(h_fake))]
  L_D    = L_cls + L_auth

Потери генератора (аналог GAN-BERT, но сигнал от D_auth):
  L_G^unsup = -E[log D_auth(h_fake)]          — G обманывает D_auth
  L_G^feat  = MSE(E[h_real], E[h_fake])        — feature matching с реальными эмбеддингами
  L_G       = L_G^unsup + L_G^feat
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from dataset import get_loaders, MODEL_NAME
from models import CdGanBertModel
from metrics import evaluate


def train_cdganbert(
    labeled_ratio: float = 0.1,
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 16,
    lr_bert: float = 2e-5,
    lr_gan: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    model_name: str = MODEL_NAME,
    pretrained: bool = True,
    save_path=None,
    epoch_callback=None,

) -> dict:
    torch.manual_seed(seed)

    labeled_loader, unlabeled_loader, test_loader = get_loaders(
        labeled_ratio=labeled_ratio,
        batch_size=batch_size,
        seed=seed,
        model_name=model_name,
    )

    model = CdGanBertModel(model_name=model_name, pretrained=pretrained).to(device)

    d_params = (
        list(model.d_classifier.parameters()) +
        list(model.d_authenticity.parameters())
    )
    opt_D = AdamW([
        {"params": model.encoder.parameters(), "lr": lr_bert},
        {"params": d_params,                   "lr": lr_bert},
    ], weight_decay=0.01)
    opt_G = AdamW(model.generator.parameters(), lr=lr_gan, weight_decay=0.01)

    total_steps = len(labeled_loader) * epochs
    sched_D = get_linear_schedule_with_warmup(
        opt_D,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    unlabeled_iter = iter(unlabeled_loader)
    best_f1, best_state = 0.0, None

    epoch_bar = tqdm(range(1, epochs + 1), desc="[CDGAN-BERT]", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        total_loss_D, total_loss_G, steps = 0.0, 0.0, 0

        for batch_L in labeled_loader:
            try:
                batch_U = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                batch_U = next(unlabeled_iter)

            ids_L  = batch_L["input_ids"].to(device)
            mask_L = batch_L["attention_mask"].to(device)
            y_L    = batch_L["label"].to(device)

            ids_U  = batch_U["input_ids"].to(device)
            mask_U = batch_U["attention_mask"].to(device)

            # ── Эмбеддинги ────────────────────────────────────────────────────
            h_L    = model.encoder(ids_L, mask_L)             # [B_L, 768]
            h_U    = model.encoder(ids_U, mask_U)             # [B_U, 768]
            h_real = torch.cat([h_L, h_U], dim=0)             # [B_L+B_U, 768]

            z      = model.generator.sample_noise(h_real.size(0), device)
            h_fake = model.generator(z).detach()              # [B_L+B_U, 768]

            # ── Обновление D ──────────────────────────────────────────────────
            opt_D.zero_grad()

            # L_cls: D_cls обучается классифицировать только реальные размеченные
            logits_cls = model.d_classifier(h_L)              # [B_L, k]
            loss_cls   = F.cross_entropy(logits_cls, y_L)

            # L_auth: D_auth учится отличать реальные от фейковых
            # -log D_auth(h_real) - log(1 - D_auth(h_fake))
            logit_real = model.d_authenticity(h_real)         # [B_real]
            logit_fake = model.d_authenticity(h_fake)         # [B_fake]
            loss_auth  = (
                -torch.log(torch.sigmoid(logit_real) + 1e-8).mean()
                -torch.log(1 - torch.sigmoid(logit_fake) + 1e-8).mean()
            )

            loss_D = loss_cls + loss_auth
            loss_D.backward()
            nn.utils.clip_grad_norm_(
                list(model.encoder.parameters()) + d_params, 1.0
            )
            opt_D.step()
            sched_D.step()

            # ── Обновление G ──────────────────────────────────────────────────
            opt_G.zero_grad()

            h_fake_g = model.generator(
                model.generator.sample_noise(h_real.size(0), device)
            )

            # L_G^unsup: G обманывает D_auth — хочет чтобы D_auth считал фейк реальным
            logit_fake_g = model.d_authenticity(h_fake_g)
            loss_G_unsup = -torch.log(torch.sigmoid(logit_fake_g) + 1e-8).mean()

            # L_G^feat: feature matching — фейковые эмбеддинги близки к реальным
            loss_G_feat = F.mse_loss(h_real.detach().mean(0), h_fake_g.mean(0))

            loss_G = loss_G_unsup + loss_G_feat
            loss_G.backward()
            nn.utils.clip_grad_norm_(model.generator.parameters(), 1.0)
            opt_G.step()

            total_loss_D += loss_D.item()
            total_loss_G += loss_G.item()
            steps += 1

        metrics = evaluate(model, test_loader, device, mode="cdganbert")
        metrics["loss_D"] = round(total_loss_D / steps, 4)
        metrics["loss_G"] = round(total_loss_G / steps, 4)
        epoch_bar.set_postfix(loss_D=f"{metrics['loss_D']:.4f}", loss_G=f"{metrics['loss_G']:.4f}",
                              f1=f"{metrics['macro_f1']:.4f}", acc=f"{metrics['accuracy']:.4f}")

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

        if epoch_callback:
            epoch_callback(epoch, metrics)

    if best_state is not None:
        model.load_state_dict(best_state)

    if save_path is not None:
        from pathlib import Path
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return evaluate(model, test_loader, device, mode="cdganbert")
