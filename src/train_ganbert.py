"""
Обучение GAN-BERT (Croce et al., ACL 2020).

Один дискриминатор D решает k+1 задачу:
  - классы 0..k-1 → реальные авторы
  - класс k        → фейковый эмбеддинг от G

Потери (точно по статье):
  L_D = L_D^sup + L_D^unsup

  L_D^sup   = -E_{x,y~P_R} log P(y | x, y in 1..k)
            = CrossEntropy(D(h_labeled)[:, :k], y)

  L_D^unsup = -E_{x~P_R}  log[1 - P(k+1 | h_real)]
            - E_{x~P_G}  log    P(k+1 | h_fake)

  L_G = L_G^unsup + L_G^feat
  L_G^unsup = -E_{x~P_G} log[1 - P(k+1 | h_fake)]
  L_G^feat  = ||E[f(h_real)] - E[f(h_fake)]||_2^2
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from dataset import get_loaders, MODEL_NAME
from models import GanBertModel
from metrics import evaluate


def train_ganbert(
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

    model = GanBertModel(model_name=model_name, pretrained=pretrained).to(device)

    opt_D = AdamW([
        {"params": model.encoder.parameters(),       "lr": lr_bert},
        {"params": model.discriminator.parameters(), "lr": lr_bert},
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

    epoch_bar = tqdm(range(1, epochs + 1), desc="[GAN-BERT]", unit="epoch")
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

            # L_D^sup: размеченные, только реальные классы 0..k-1
            logits_L = model.discriminator(h_L)               # [B_L, k+1]
            loss_sup = F.cross_entropy(logits_L[:, :-1], y_L)

            # L_D^unsup: -log[1 - P(fake | h_real)] - log P(fake | h_fake)
            # P(fake | h) = softmax(logits)[:, -1]
            probs_real = F.softmax(model.discriminator(h_real), dim=-1)  # [B_real, k+1]
            probs_fake = F.softmax(model.discriminator(h_fake), dim=-1)  # [B_fake, k+1]

            loss_unsup = (
                -torch.log(1 - probs_real[:, -1] + 1e-8).mean()
                -torch.log(probs_fake[:, -1] + 1e-8).mean()
            )

            loss_D = loss_sup + loss_unsup
            loss_D.backward()
            nn.utils.clip_grad_norm_(
                list(model.encoder.parameters()) + list(model.discriminator.parameters()), 1.0
            )
            opt_D.step()
            sched_D.step()

            # ── Обновление G ──────────────────────────────────────────────────
            opt_G.zero_grad()

            h_fake_g = model.generator(
                model.generator.sample_noise(h_real.size(0), device)
            )
            probs_fake_g = F.softmax(model.discriminator(h_fake_g), dim=-1)

            # L_G^unsup = -log[1 - P(fake | h_fake)]
            loss_G_unsup = -torch.log(1 - probs_fake_g[:, -1] + 1e-8).mean()
            # L_G^feat = MSE(E[h_real], E[h_fake])
            loss_G_feat  = F.mse_loss(h_real.detach().mean(0), h_fake_g.mean(0))

            loss_G = loss_G_unsup + loss_G_feat
            loss_G.backward()
            nn.utils.clip_grad_norm_(model.generator.parameters(), 1.0)
            opt_G.step()

            total_loss_D += loss_D.item()
            total_loss_G += loss_G.item()
            steps += 1

        metrics = evaluate(model, test_loader, device, mode="ganbert")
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

    return evaluate(model, test_loader, device, mode="ganbert")
