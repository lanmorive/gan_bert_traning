"""
Парсер текстов песен с genius.com через Playwright.
Собирает строфы по 6 артистам, сохраняет в CSV с разметкой автора.

Использование:
    python3 scraper.py                        # собрать всё
    python3 scraper.py --artist kino          # только один артист
    python3 scraper.py --song-limit 20        # макс. 20 песен на артиста
    python3 scraper.py --dummy                # без сети (фиктивные данные)

URL-паттерн:
    Список песен: https://genius.com/artists/{ArtistSlug}/songs
    Текст песни:  https://genius.com/{Artist-song-title-lyrics}
"""

import csv
import os
import re
import time
import random
import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Конфигурация артистов ────────────────────────────────────────────────────

@dataclass
class Artist:
    label: str         # метка класса в датасете
    genius_slug: str   # slug в URL genius.com/artists/{slug}/songs (для Playwright)
    genius_name: str   # точное имя для поиска через lyricsgenius API
    name: str          # имя для логов
    genius_id: Optional[int] = None  # прямой ID артиста на Genius (обходит неточный поиск)

ARTISTS: list[Artist] = [
    Artist(label="dora",                  genius_slug="Dora",                  genius_name="Дора",                  name="Дора"),
    Artist(label="grazhdanskaya_oborona", genius_slug="Grazhdanskaya-Oborona", genius_name="Гражданская Оборона",   name="Гражданская Оборона"),
    Artist(label="dayte_tank",            genius_slug="Dayte-Tank",            genius_name="Дайте Танк (!)",        name="Дайте танк (!)"),
    Artist(label="morgenshtern",          genius_slug="Morgenshtern",          genius_name="MORGENSHTERN",          name="Моргенштерн"),
    Artist(label="monetochka",            genius_slug="Monetochka",            genius_name="Монеточка",             name="Монеточка"),
    Artist(label="kino",                  genius_slug="Kino",                  genius_name="Кино",                  name="Кино"),
]

# ─── Обработка текста ─────────────────────────────────────────────────────────

JUNK_RE = re.compile(
    r"(\[.{1,30}\])"            # теги типа [Куплет 1], [Chorus]
    r"|(EmbedShare)"
    r"|(You might also like)"
    r"|(See .+ Live)"
    r"|(\d+\s*Contributor)",
    re.IGNORECASE,
)


def clean_lyrics(raw: str) -> str:
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if JUNK_RE.search(line):
            lines.append("")
            continue
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def split_into_strophes(text: str, min_lines: int = 3, max_lines: int = 6) -> list[str]:
    strophes = []
    for block in re.split(r"\n{2,}", text):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if min_lines <= len(lines) <= max_lines:
            joined = "\n".join(lines)
            if not JUNK_RE.search(joined):
                strophes.append(joined)
    return strophes


def has_cyrillic(text: str) -> bool:
    return bool(re.search("[а-яёА-ЯЁ]", text))

# ─── Playwright-парсер ────────────────────────────────────────────────────────

def get_song_urls(page, artist: Artist, limit: Optional[int] = None) -> list[str]:
    """Собирает ссылки на тексты со страницы /artists/{slug}/songs."""
    url = f"https://genius.com/artists/{artist.genius_slug}/songs?sort=popularity"
    log.info("[%s] Открываю список песен: %s", artist.name, url)

    try:
        page.goto(url, timeout=20000, wait_until="domcontentloaded")
        # Ждём пока загрузится список
        page.wait_for_selector("a[href*='-lyrics']", timeout=10000)
    except Exception as e:
        log.warning("[%s] Не удалось дождаться загрузки: %s", artist.name, e)

    # Прокручиваем страницу чтобы подгрузить больше песен
    for _ in range(3):
        page.keyboard.press("End")
        time.sleep(1.0)

    html = page.content()
    soup_links = re.findall(r'href="(https://genius\.com/[^"]*-lyrics)"', html)
    # Убираем дубли и переводы/романизации
    seen = set()
    urls = []
    for link in soup_links:
        # Пропускаем аннотации и переводы
        if any(x in link for x in ["/annotations/", "/albums/", "romanized", "translation"]):
            continue
        if link not in seen:
            seen.add(link)
            urls.append(link)

    if limit:
        urls = urls[:limit]

    log.info("[%s] Найдено %d песен", artist.name, len(urls))
    return urls


def parse_song(page, url: str) -> list[str]:
    """Извлекает строфы с одной страницы текста."""
    try:
        page.goto(url, timeout=20000, wait_until="domcontentloaded")
        page.wait_for_selector("[data-lyrics-container]", timeout=8000)
    except Exception:
        return []

    # Извлекаем текст из всех блоков с текстом
    raw_parts = page.evaluate("""
        () => {
            const blocks = document.querySelectorAll('[data-lyrics-container]');
            return Array.from(blocks).map(b => {
                // Заменяем br на newline
                b.querySelectorAll('br').forEach(br => br.replaceWith('\\n'));
                return b.innerText;
            }).join('\\n\\n');
        }
    """)

    if not raw_parts or not has_cyrillic(raw_parts):
        return []

    cleaned = clean_lyrics(raw_parts)
    return split_into_strophes(cleaned)


def scrape_artist(page, artist: Artist, song_limit: Optional[int] = None) -> list[dict]:
    urls = get_song_urls(page, artist, limit=song_limit)
    if not urls:
        return []

    records = []
    for i, url in enumerate(urls, 1):
        strophes = parse_song(page, url)
        song_slug = url.rstrip("/").split("/")[-1].replace("-lyrics", "")
        for strophe in strophes:
            records.append({
                "text":       strophe,
                "label":      artist.label,
                "song":       song_slug,
                "source_url": url,
            })
        log.info("[%s] %d/%d  %-45s → %d строф",
                 artist.name, i, len(urls), song_slug[:45], len(strophes))
        time.sleep(random.uniform(0.5, 1.2))

    log.info("[%s] Итого строф: %d", artist.name, len(records))
    return records

# ─── lyricsgenius API ────────────────────────────────────────────────────────

def _scrape_via_api(genius, artist: Artist, max_songs: int = 50) -> list[dict]:
    """Собирает тексты через lyricsgenius (Genius API)."""
    log.info("[%s] Ищу через Genius API...", artist.name)
    try:
        if artist.genius_id:
            # Прямой поиск по ID — обходит проблему неточного поиска по имени
            result = genius.search_artist(
                artist.genius_name,
                max_songs=max_songs,
                sort="popularity",
                artist_id=artist.genius_id,
            )
        else:
            result = genius.search_artist(
                artist.genius_name,
                max_songs=max_songs,
                sort="popularity",
            )
    except Exception as e:
        log.error("[%s] Ошибка API: %s", artist.name, e)
        return []

    if result is None:
        log.warning("[%s] Артист не найден", artist.name)
        return []

    records = []
    songs = result.songs
    total_songs = len(songs)

    try:
        from tqdm import tqdm
        iterator = tqdm(songs, desc=f"{artist.name}", unit="песня",
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]")
    except ImportError:
        iterator = songs

    for i, song in enumerate(iterator, 1):
        if not song.lyrics:
            continue
        if not has_cyrillic(song.lyrics):
            continue
        cleaned = clean_lyrics(song.lyrics)
        strophes = split_into_strophes(cleaned)
        for strophe in strophes:
            records.append({
                "text":       strophe,
                "label":      artist.label,
                "song":       song.title,
                "source_url": song.url,
            })
        log.info("[%s] %d/%d  %-40s → %d строф (итого: %d)",
                 artist.name, i, total_songs, song.title[:40], len(strophes), len(records))
        time.sleep(0.3)

    log.info("[%s] ✓ Готово: %d строф из %d песен", artist.name, len(records), total_songs)
    return records


# ─── Фиктивные данные (без сети) ─────────────────────────────────────────────

DUMMY_SAMPLES: dict[str, list[str]] = {
    "dora": [
        "Я надену всё лучшее сразу\nПусть завидует весь этот свет\nЯ не сделала лишнего шага\nПросто вышла на первый свет",
        "Гей гей гей я хочу домой\nГде тепло и где мамин борщ\nГей гей гей я иду домой\nНа душе у меня хорошо",
        "Ты звонишь мне в три часа ночи\nГоворишь что скучаешь вновь\nЯ молчу и закрываю очи\nПомню всё что была любовь",
        "Розовое вино в бокале\nМы с тобою почти как пара\nТы мне снился раньше в мечтах\nА теперь ты стоишь в дверях",
        "Буду петь пока не устану\nБуду петь для тебя одного\nЯ вернусь к тебе спозаранку\nПринесу тебе молоко",
        "На районе меня знают все\nЯ хожу в одних и тех же\nМне не нужен твой мерседес\nЯ и так в порядке здесь",
    ],
    "grazhdanskaya_oborona": [
        "Всё идёт по плану\nВсё идёт по плану\nВсё идёт по плану\nВсё идёт по плану",
        "Боже храни этот мир от любви\nОт этих ночных разговоров\nОт пьяных созвездий плывущих в крови\nОт медленных снов и укоров",
        "Я не верю в анархию\nЯ не верю в порядок\nЯ смотрю в глаза людей\nИ вижу только взгляды",
        "Солнце светит и трава растёт\nГде-то плачет а где-то смеётся\nВсё проходит всё идёт вперёд\nИ никто из нас не остаётся",
        "Русское поле экспериментов\nГде бродят тени декабристов\nТам где кончаются аплодисменты\nНачинается путь гармонистов",
        "Нам нужна одна победа\nОдна на всех мы за ценой не постоим\nНам нужна одна победа\nОдна на всех мы за ценой не постоим",
    ],
    "dayte_tank": [
        "Я живу в городе где нет тебя\nГде трамваи идут не туда\nГде деревья растут не любя\nИ не помнят свои города",
        "Синтетика льётся в ушах\nМир состоит из помех\nТы говоришь на семи языках\nНо молчишь обо всём",
        "Осколки слов на дне стакана\nФонарь мигает у окна\nВсё было правдой было странным\nТеперь лишь память и стена",
        "Электричество в руках\nРавнодушие в глазах\nМы говорим на разных языках\nОдин и тот же страх",
        "Здесь нет дорог есть только направления\nЗдесь нет людей есть только отражения\nЗдесь нет любви есть только притяжения\nЗдесь нет конца есть только продолжения",
        "Маленький город большие мечты\nМы уезжаем ранним утром\nНас провожают только коты\nИ мутный рассвет перламутром",
    ],
    "morgenshtern": [
        "Алкоголик рок-н-ролл\nЯ живу не по правилам\nВзял от жизни всё\nЧто она мне ставила",
        "Я не такой как вы думаете\nЯ сложнее чем кажется\nВы меня не понимаете\nНо это не важно",
        "Деньги это бумага\nНо без них никуда\nЯ иду только прямо\nТам где светит звезда",
        "Мама говорила будь хорошим\nА я стал собой\nПусть не всем это нравится\nЯ иду за мечтой",
        "Молодой и злой иду вперёд\nМне не страшен этот поворот\nВсе смеялись надо мной тогда\nНо кто смеётся нынче господа",
        "Новый день новый шанс\nЯ беру от жизни всё что дано\nНет преград для нас\nМы идём вперёд давно",
    ],
    "monetochka": [
        "Я учила химию чтобы понять\nКак мне перестать о тебе думать\nЯ читала физику чтобы узнать\nКак разлюбить и не промахнуться",
        "Двадцать первый век на дворе\nА я всё ещё верю в любовь\nСижу одна в своей норе\nИ слушаю старый рок-н-ролл",
        "Скучные люди в скучных городах\nЖдут чего-то от жизни\nСкучные сны в скучных снах\nО несбывшихся мыслях",
        "Мне бы хотелось стать лучше\nЧем я есть на самом деле\nМне бы хотелось быть круче\nНо я путаюсь в целях",
        "Осень пришла незаметно\nЯ не успела проститься с летом\nВсё что казалось бесценным\nСтало просто приметой",
        "Я не умею прощаться\nЯ всегда ухожу по-английски\nЛучше по-тихому распрощаться\nЧем стоять у порога близко",
    ],
    "kino": [
        "Перемен требуют наши сердца\nПеремен требуют наши глаза\nВ нашем смехе и в наших слезах\nИ в пульсации вен перемены",
        "Группа крови на рукаве\nМой порядковый номер на рукаве\nПожелай мне удачи в бою\nПожелай мне не остаться в этой траве",
        "Я иду по пустому городу\nМне навстречу никто не идёт\nТолько ветер гуляет по городу\nДа фонарь на углу устал",
        "Звезда по имени Солнце\nЧёрная тень за спиной\nЗвезда по имени Солнце\nИ это конец этот мир придуман не нами",
        "Следи за собой будь осторожен\nСледи за собой\nТы знаешь в этом мире всё возможно\nНо всё же следи за собой",
        "Мама мы все сошли с ума\nМама мы все сошли с ума\nКружится голова\nСмотрю на облака",
    ],
}


def generate_dummy_data(multiplier: int = 10) -> list[dict]:
    records = []
    for label, strophes in DUMMY_SAMPLES.items():
        for i, strophe in enumerate(strophes):
            for m in range(multiplier):
                records.append({
                    "text":       strophe,
                    "label":      label,
                    "song":       f"dummy_song_{i}",
                    "source_url": f"dummy://{label}/{i}",
                })
    log.info("Сгенерировано %d записей (%d классов)", len(records), len(DUMMY_SAMPLES))
    return records

# ─── Сохранение и статистика ──────────────────────────────────────────────────

def save_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "song", "source_url"])
        writer.writeheader()
        writer.writerows(records)
    log.info("Сохранено %d строф → %s", len(records), path)


def append_csv(records: list[dict], path: Path) -> None:
    """Дописывает записи в существующий CSV (без перезаписи заголовка)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label", "song", "source_url"])
        if write_header:
            writer.writeheader()
        writer.writerows(records)
    log.info("  → Дописано %d строф в %s", len(records), path)


def print_stats(records: list[dict]) -> None:
    from collections import Counter
    counts = Counter(r["label"] for r in records)
    total = sum(counts.values())
    log.info("─── Статистика датасета ───────────────────")
    for label, count in sorted(counts.items(), key=lambda x: -x[1]):
        bar = "█" * (count * 30 // total)
        log.info("  %-30s %5d  (%4.1f%%)  %s", label, count, count / total * 100, bar)
    log.info("  %-30s %5d", "ИТОГО", total)
    log.info("───────────────────────────────────────────")

# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Парсер текстов с genius.com через Playwright")
    parser.add_argument("--token",      type=str, default=None,
                        help="Genius API токен (или env GENIUS_TOKEN)")
    parser.add_argument("--dummy",      action="store_true",
                        help="Фиктивные данные без сети")
    parser.add_argument("--artist",     type=str, default=None,
                        help="Только один артист (по label, напр. kino)")
    parser.add_argument("--song-limit", type=int, default=50,
                        help="Макс. песен на артиста (default: 50)")
    parser.add_argument("--out",        type=str,
                        default=str(Path(__file__).parent / "data" / "lyrics_raw.csv"),
                        help="Путь для CSV")
    args = parser.parse_args()

    out_path = Path(args.out)

    if args.dummy:
        records = generate_dummy_data()
        save_csv(records, out_path)
        print_stats(records)
        return

    artists = ARTISTS
    if args.artist:
        artists = [a for a in ARTISTS if a.label == args.artist]
        if not artists:
            log.error("Неизвестный артист: %s\nДоступные: %s",
                      args.artist, [a.label for a in ARTISTS])
            return

    token = args.token or os.environ.get("GENIUS_TOKEN")

    # Если файл уже есть — не затираем, продолжаем с того места
    existing_labels: set[str] = set()
    if out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            existing_labels = {row["label"] for row in csv.DictReader(f)}
        if existing_labels:
            log.info("Уже собраны: %s — пропускаем", existing_labels)
            artists = [a for a in artists if a.label not in existing_labels]

    all_records: list[dict] = []

    if token:
        import lyricsgenius
        genius = lyricsgenius.Genius(
            token,
            skip_non_songs=True,
            excluded_terms=["(Remix)", "(Live)", "(Cover)", "Romanized", "Translation"],
            remove_section_headers=True,
        )
        genius.verbose = False

        for n, artist in enumerate(artists, 1):
            log.info("━━━ Артист %d/%d: %s ━━━", n, len(artists), artist.name)
            records = _scrape_via_api(genius, artist, max_songs=args.song_limit)
            if records:
                append_csv(records, out_path)
                all_records.extend(records)
    else:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
                locale="ru-RU",
            )
            page = context.new_page()
            page.route("**/*.{png,jpg,jpeg,gif,svg,woff,woff2}", lambda r: r.abort())
            for n, artist in enumerate(artists, 1):
                log.info("━━━ Артист %d/%d: %s ━━━", n, len(artists), artist.name)
                records = scrape_artist(page, artist, song_limit=args.song_limit)
                if records:
                    append_csv(records, out_path)
                    all_records.extend(records)
            browser.close()

    if not out_path.exists():
        log.error("Данные не собраны. Попробуйте --dummy")
        return

    # Читаем финальный CSV для статистики
    with open(out_path, encoding="utf-8") as f:
        all_records = list(csv.DictReader(f))

    log.info("\n")
    print_stats(all_records)


if __name__ == "__main__":
    main()
