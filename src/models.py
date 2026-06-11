"""
Архитектура моделей для BERT / GAN-BERT / CDGAN-BERT.

Задача: классификация по 6 авторам (grazhdanskaya_oborona, kino, dayte_tank, dora, monetochka, morgenshtern).

Схема потоков данных:
    BERT encoder  →  h ∈ R^768  (CLS-эмбеддинг)

    Generator:    z ∈ R^noise_dim  →  G(z) ∈ R^768  (фейковый эмбеддинг)

    GAN-BERT (один дискриминатор):
        D(h) → logits ∈ R^(k+1)   классы 0..k-1 = реальные авторы, класс k = фейк

    CDGAN-BERT (два дискриминатора):
        D_classifier(h_real)  → logits ∈ R^k    только реальные примеры → автор
        D_authenticity(h)     → logit  ∈ R^1     real/fake для всех примеров
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig

from dataset import MODEL_NAME, NUM_CLASSES

# ─── BERT encoder ─────────────────────────────────────────────────────────────

class BertEncoder(nn.Module):
    """ruBERT-энкодер. pretrained=False — случайная инициализация той же архитектуры."""

    def __init__(self, model_name: str = MODEL_NAME, freeze: bool = False, pretrained: bool = True):
        super().__init__()
        if pretrained:
            self.bert = AutoModel.from_pretrained(model_name)
        else:
            config = AutoConfig.from_pretrained(model_name)
            self.bert = AutoModel.from_config(config)
        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        h   = out.last_hidden_state[:, 0, :]          # [B, 768]
        return F.dropout(h, p=0.2, training=self.training)  # вариант 3: регуляризация


# ─── Generator ────────────────────────────────────────────────────────────────

class Generator(nn.Module):
    """
    MLP: z ~ N(0,I) ∈ R^noise_dim  →  fake_h ∈ R^hidden_dim.

    Выход имеет тот же размер что CLS-эмбеддинг BERT (768),
    поэтому дискриминатор не знает источник вектора.
    """

    def __init__(self, noise_dim: int = 100, hidden_dim: int = 768):
        super().__init__()
        # вариант 2: упрощённый G — труднее D его "победить"
        self.net = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 768),
            nn.LayerNorm(768),
            nn.Tanh(),
        )
        self.noise_dim  = noise_dim
        self.hidden_dim = hidden_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)   # [B, 768]

    def sample_noise(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randn(batch_size, self.noise_dim, device=device)


# ─── GAN-BERT discriminator (k+1 классов) ────────────────────────────────────

class GanBertDiscriminator(nn.Module):
    """
    Единый дискриминатор GAN-BERT.
    Классы 0..k-1 — реальные авторы, класс k — фейк.
    """

    def __init__(self, hidden_dim: int = 768, num_classes: int = NUM_CLASSES, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes + 1),   # k реальных + 1 фейк
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)   # [B, k+1]


# ─── CDGAN-BERT discriminators ────────────────────────────────────────────────

class DClassifier(nn.Module):
    """
    D_classifier: принимает только реальные эмбеддинги.
    Предсказывает автора (0..k-1).
    Обучается только на размеченных примерах.
    """

    def __init__(self, hidden_dim: int = 768, num_classes: int = NUM_CLASSES, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)   # [B, k]


class DAuthenticity(nn.Module):
    """
    D_authenticity: принимает реальные И фейковые эмбеддинги.
    Предсказывает real (1) или fake (0).
    Обучается на всех примерах (labeled + unlabeled + fake).
    """

    def __init__(self, hidden_dim: int = 768, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)   # [B]


# ─── Готовые сборки моделей ───────────────────────────────────────────────────

class BertBaseline(nn.Module):
    """Простой BERT + классификатор. Не использует GAN."""

    def __init__(self, model_name: str = MODEL_NAME, num_classes: int = NUM_CLASSES,
                 dropout: float = 0.1, pretrained: bool = True):
        super().__init__()
        self.encoder    = BertEncoder(model_name, pretrained=pretrained)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(768, num_classes),
        )

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids, attention_mask)
        return self.classifier(h)   # [B, k]


class GanBertModel(nn.Module):
    """Контейнер для GAN-BERT: encoder + generator + discriminator."""

    def __init__(self, model_name: str = MODEL_NAME, noise_dim: int = 100, pretrained: bool = True):
        super().__init__()
        self.encoder       = BertEncoder(model_name, pretrained=pretrained)
        self.generator     = Generator(noise_dim)
        self.discriminator = GanBertDiscriminator()


class CdGanBertModel(nn.Module):
    """Контейнер для CDGAN-BERT: encoder + generator + D_cls + D_auth."""

    def __init__(self, model_name: str = MODEL_NAME, noise_dim: int = 100, pretrained: bool = True):
        super().__init__()
        self.encoder         = BertEncoder(model_name, pretrained=pretrained)
        self.generator       = Generator(noise_dim)
        self.d_classifier    = DClassifier()
        self.d_authenticity  = DAuthenticity()
