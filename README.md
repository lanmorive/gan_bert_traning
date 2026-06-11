# GAN-BERT / CDGAN-BERT: Атрибуция авторства русских текстов

Полуобучаемая классификация авторства текстов песен на уровне строф. Сравниваются три подхода — BERT baseline, GAN-BERT и CDGAN-BERT — при различном количестве размеченных данных (10–100%).

## Задача

Классифицировать фрагменты текста (строфы) по автору. 6 классов:

| Метка | Исполнитель |
|---|---|
| `grazhdanskaya_oborona` | Гражданская Оборона |
| `kino` | Кино |
| `dayte_tank` | Дайте Танк (!) |
| `dora` | Дора |
| `monetochka` | Монеточка |
| `morgenshtern` | Моргенштерн |

## Модели

### BERT Baseline
Стандартный файн-тюнинг: CLS-токен → Dropout(0.1) → Linear(768→6) → CrossEntropy. Используются только размеченные примеры.

### GAN-BERT
Один дискриминатор с k+1 выходами (6 авторов + класс «фейк»). Генератор создаёт фейковые эмбеддинги размерности 768 из шума z~N(0,I). Дискриминатор обучается на размеченных, неразмеченных реальных примерах и сгенерированных фейках.

### CDGAN-BERT
Два дискриминатора:
- **D\_cls** — классификатор авторов (k классов), обучается только на размеченных реальных примерах
- **D\_auth** — бинарный real/fake, обучается на всех примерах

Генератор обманывает D\_auth; дополнительно минимизируется feature matching loss.

## Архитектура

```
Входной текст → токенизатор ruBERT → [CLS]-токен → h ∈ R^768

Генератор: z ∈ R^100 → Linear(256) → LN → LReLU → Linear(768) → LN → Tanh → h_fake ∈ R^768

GAN-BERT D:   h → Dropout → Linear(256) → LReLU → Dropout → Linear(7) → логиты
CDGAN D_cls:  h_labeled → ... → Linear(6)
CDGAN D_auth: h_all     → ... → Linear(1) → squeeze
```

## Гиперпараметры

| Параметр | Значение |
|---|---|
| Backbone | DeepPavlov/rubert-base-cased |
| Максимальная длина | 128 токенов |
| Размер батча | 16 |
| Эпох | 20 |
| Оптимизатор | AdamW |
| Learning rate (BERT) | 2e-5 |
| Learning rate (GAN) | 1e-4 |
| Weight decay | 0.01 |
| Warmup | 10% шагов |
| Gradient clipping | 1.0 |
| Размерность шума | 100 |
| Скрытый слой генератора | 256 |
| Скрытый слой дискриминатора | 256 |
| Метрика | Macro F1 |

## Результаты (Macro F1, среднее по 3 сидам)

| Доля разметки | BERT | GAN-BERT | CDGAN-BERT |
|---|---|---|---|
| 10% | 0.419 | 0.421 | **0.462** |
| 25% | 0.542 | 0.569 | **0.561** |
| 50% | 0.655 | 0.665 | **0.674** |
| 100% | 0.800 | 0.813 | **0.803** |

CDGAN-BERT даёт наиболее стабильный прирост над BERT baseline, особенно при малом количестве размеченных данных (10–25%).

## Структура проекта

```
gan_bert_final/
├── src/
│   ├── dataset.py          # Загрузка данных, токенизация, стратифицированный сплит
│   ├── models.py           # BertEncoder, Generator, дискриминаторы, контейнеры моделей
│   ├── metrics.py          # evaluate(), Macro F1 / accuracy
│   ├── train_bert.py       # Цикл обучения BERT baseline
│   ├── train_ganbert.py    # Цикл обучения GAN-BERT
│   └── train_cdganbert.py  # Цикл обучения CDGAN-BERT
├── data/
│   └── lyrics_raw.csv      # Датасет (строфы, размечены по автору)
├── plots/                  # Графики (кривые F1, гистограммы, t-SNE)
├── experiment.py           # Запуск всех экспериментов по моделям и долям разметки
├── visualize.py            # Построение графиков из results.csv
├── analyze.py              # Анализ датасета
├── interpret.py            # Интерпретация через SHAP / attention
├── scraper.py              # Скрипт сбора данных
├── results.csv             # Результаты экспериментов (все сиды)
└── results_epochs.csv      # Метрики по эпохам
```

## Запуск

```bash
# Установка зависимостей
pip install torch transformers scikit-learn tqdm

# Запустить все эксперименты
python experiment.py

# Построить графики
python visualize.py

# Пример одного запуска
python -c "
from src.train_cdganbert import train_cdganbert
metrics = train_cdganbert(labeled_ratio=0.1, epochs=20)
print(metrics)
"
```

## Разбивка данных

Стратифицированный сплит по строфам (не по песням) для равномерного распределения классов:
- **Тест**: 20% всех строф (фиксированный, стратифицированный)
- **Train размеченный**: `labeled_ratio × 80%` (стратифицированный)
- **Train неразмеченный**: оставшиеся 80% без меток

## Ссылки

- Croce et al. (2020). [GAN-BERT: Generative Adversarial Learning for Robust Text Classification with a Bunch of Labeled Examples](https://aclanthology.org/2020.acl-main.191/)
- Hua et al. (2023). CDGAN-BERT. Knowledge-Based Systems.
- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers.
- Kuratov & Arkhipov (2019). [DeepPavlov/rubert-base-cased](https://huggingface.co/DeepPavlov/rubert-base-cased).
