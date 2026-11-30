import argparse
import os
import random
import re
import time
import urllib.request
import json
import yaml
from datasets import load_dataset


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(SCRIPT_DIR, "params.yaml")


def load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def clean_text(text: str, clean_cfg: dict) -> str:
    # 1. Obcięcie stopek redakcyjnych Wolnych Lektur (partition zawsze zwraca krotkę 3 elementów)
    markers = (
        "-----",
        "Ta lektura, podobnie jak tysiące innych",
        "Wszystkie zasoby Wolnych Lektur",
    )
    for marker in markers:
        if marker in text:
            text, _, _ = text.partition(marker)

    # 2. Usunięcie bloków tabel Wiki {| ... |} oraz szablonów {{ ... }}
    text = re.sub(r"\{\|[\s\S]*?\|\}", "", text)
    text = re.sub(r"\{\{[^}]*\}\}", "", text)

    # 3. Usunięcie znaczników HTML (<ref>, <br>, <div>, <span> itp.)
    text = re.sub(r"<[^>]+>", "", text)

    # 4. Usunięcie przypisów w nawiasach kwadratowych, np. [przypis red.]
    if clean_cfg.get("remove_bracket_notes", True):
        text = re.sub(r"\[[^\]]{1,40}\]", "", text)

    min_len = int(clean_cfg.get("min_line_length", 3))
    cleaned_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()

        # Odrzucanie linii zbyt krótkich
        if len(line) < min_len:
            continue

        # Odrzucanie pozostałości tabel Wiki, list technicznych i kodów formatowania
        if line.startswith(("|", "!", "{", "}", "*", "#", ";", ":")):
            continue

        # Odrzucanie linii zawierających atrybuty HTML/CSS z tabel Wikipedii
        if any(attr in line for attr in ("class=", "style=", "rowspan=", "colspan=", "align=")):
            continue

        # Normalizacja wielokrotnych spacji wewnątrz linii
        line = re.sub(r"\s{2,}", " ", line)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def fetch_json_with_retry(url: str, retries: int = 3):
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "pl-PL,pl;q=0.9,en;q=0.8",
    }
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read().decode("utf-8", errors="ignore").strip()
                if not raw:
                    raise ValueError("Serwer zwrócił pustą odpowiedź")
                if raw.startswith("<"):
                    raise ValueError("Serwer zwrócił HTML zamiast JSON")
                return json.loads(raw)
        except Exception as e:
            if attempt == retries:
                raise RuntimeError(f"Nie udało się pobrać JSON z {url}: {e}")
            time.sleep(2 * attempt)


def fetch_wolne_lektury(target_bytes: int, wl_cfg: dict, clean_cfg: dict) -> list[str]:
    if target_bytes <= 0:
        return []

    print(f"1/2 Pobieranie książek z Wolnych Lektur (cel: {target_bytes / (1024*1024):.1f} MB)...")

    api_url = wl_cfg["api_url"].strip().rstrip("/")
    if api_url.endswith("wolnelektury.pl"):
        api_url += "/api/books"
    if "?" not in api_url:
        api_url += "/?format=json"

    min_book_chars = int(wl_cfg.get("min_book_chars", 2000))
    chunk_lines = int(wl_cfg.get("chunk_lines", 15))
    delay_sec = float(wl_cfg.get("request_delay_sec", 0.2))

    collected_chunks = []
    collected_bytes = 0

    try:
        books = fetch_json_with_retry(api_url)
        target_kind = wl_cfg.get("book_kind", "Epika")
        if target_kind == "all":
            filtered_books = [b for b in books if b.get("href")]
        else:
            filtered_books = [
                b for b in books
                if b.get("kind") == target_kind and b.get("href")
            ]
        random.shuffle(filtered_books)

        headers = {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
        }

        for book in filtered_books:
            if collected_bytes >= target_bytes:
                break
            try:
                detail_url = book["href"].rstrip("/") + "/?format=json"
                details = fetch_json_with_retry(detail_url, retries=2)

                txt_url = details.get("txt")
                if not txt_url:
                    continue

                txt_req = urllib.request.Request(txt_url, headers=headers)
                with urllib.request.urlopen(txt_req, timeout=30) as t_resp:
                    raw_text = t_resp.read().decode("utf-8", errors="ignore")

                cleaned = clean_text(raw_text, clean_cfg)
                if len(cleaned) < min_book_chars:
                    continue

                lines = cleaned.splitlines()
                for i in range(0, len(lines), chunk_lines):
                    block = "\n".join(lines[i : i + chunk_lines])
                    collected_chunks.append(block)

                b_len = len(cleaned.encode("utf-8"))
                collected_bytes += b_len
                print(f"   + {book.get('title', 'Książka')} ({collected_bytes / (1024*1024):.2f} / {target_bytes / (1024*1024):.1f} MB)")
                time.sleep(delay_sec)
            except Exception:
                continue

    except Exception as e:
        print(f"   ! Problem z API wolnelektury.pl ({e}). Przełączam na źródło zapasowe (Wikiźródła PL)...")
        ds = load_dataset("wikimedia/wikisource", "20231201.pl", split="train", streaming=True)
        for row in ds:
            if collected_bytes >= target_bytes:
                break
            text = row.get("text", "")
            cleaned = clean_text(text, clean_cfg)
            if len(cleaned) < min_book_chars:
                continue
            lines = cleaned.splitlines()
            for i in range(0, len(lines), chunk_lines):
                collected_chunks.append("\n".join(lines[i : i + chunk_lines]))
            collected_bytes += len(cleaned.encode("utf-8"))
            if len(collected_chunks) % 200 == 0:
                print(f"   + Pobrano fragmenty literatury ({collected_bytes / (1024*1024):.2f} / {target_bytes / (1024*1024):.1f} MB)")

    return collected_chunks


def fetch_wikipedia_pl(target_bytes: int, wiki_cfg: dict, clean_cfg: dict) -> list[str]:
    if target_bytes <= 0:
        return []

    print(f"2/2 Pobieranie artykułów z polskiej Wikipedii (cel: {target_bytes / (1024*1024):.1f} MB)...")
    ds = load_dataset(
        wiki_cfg["dataset_name"],
        wiki_cfg["dataset_config"],
        split="train",
        streaming=True,
    )

    min_article_chars = int(wiki_cfg.get("min_article_chars", 800))
    log_every = int(wiki_cfg.get("log_every_articles", 500))

    collected_chunks = []
    collected_bytes = 0
    articles_count = 0

    for row in ds:
        if collected_bytes >= target_bytes:
            break

        text = row.get("text", "")
        if len(text) < min_article_chars:
            continue

        # Odcięcie sekcji końcowych artykułów Wikipedii przez partition
        for end_sec in ("\nZobacz też\n", "\nPrzypisy\n", "\nBibliografia\n", "\nLinki zewnętrzne\n"):
            if end_sec in text:
                text, _, _ = text.partition(end_sec)

        cleaned = clean_text(text, clean_cfg)
        if len(cleaned) < 500:
            continue

        collected_chunks.append(cleaned)
        collected_bytes += len(cleaned.encode("utf-8"))
        articles_count += 1

        if articles_count % log_every == 0:
            print(f"   + Pobrano {articles_count} artykułów ({collected_bytes / (1024*1024):.2f} / {target_bytes / (1024*1024):.1f} MB)")

    return collected_chunks


def main():
    parser = argparse.ArgumentParser(
        description="Pobieranie i łączenie korpusu PL na podstawie pliku params.yaml."
    )
    parser.add_argument(
        "-c", "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Ścieżka do pliku YAML (domyślnie: {DEFAULT_CONFIG_PATH})"
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Opcjonalne nadpisanie nazwy pliku wyjściowego z YAML"
    )
    parser.add_argument(
        "-s", "--size-mb",
        type=float,
        default=None,
        help="Opcjonalne nadpisanie docelowego rozmiaru w MB z YAML"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_cfg = cfg["output"]
    wl_cfg = cfg["wolne_lektury"]
    wiki_cfg = cfg["wikipedia"]
    clean_cfg = cfg["cleaning"]

    filename = args.output if args.output is not None else out_cfg["filename"]
    total_size_mb = args.size_mb if args.size_mb is not None else float(out_cfg["total_size_mb"])
    wl_ratio = max(0.0, min(1.0, float(out_cfg["wolne_lektury_ratio"])))
    seed = int(out_cfg.get("random_seed", 42))

    if os.path.dirname(filename):
        output_path = filename
    else:
        output_path = os.path.join(SCRIPT_DIR, filename)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    total_bytes = int(total_size_mb * 1024 * 1024)
    wl_bytes = int(total_bytes * wl_ratio)
    wiki_bytes = total_bytes - wl_bytes

    random.seed(seed)
    wl_chunks = fetch_wolne_lektury(wl_bytes, wl_cfg, clean_cfg)
    wiki_chunks = fetch_wikipedia_pl(wiki_bytes, wiki_cfg, clean_cfg)

    print("Mieszanie danych i zapisywanie do pliku...")
    all_chunks = wl_chunks + wiki_chunks
    random.shuffle(all_chunks)

    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(chunk + "\n\n")

    final_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Gotowe! Zapisano {final_mb:.2f} MB czystego polskiego tekstu w: {output_path}")


if __name__ == "__main__":
    main()
