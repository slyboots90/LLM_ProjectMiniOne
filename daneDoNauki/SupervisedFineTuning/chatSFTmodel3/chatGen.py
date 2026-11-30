import argparse
import json
import os
import random
import yaml
from datasets import load_dataset


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(SCRIPT_DIR, "params.yaml")

# Podstawowe rozmowy o tożsamości, powitaniach oraz ograniczeniach modelu
CORE_DIALOGS = [
    ("Cześć", "Cześć! W czym mogę Ci dzisiaj pomóc?"),
    ("Czesc", "Cześć! W czym mogę Ci dzisiaj pomóc?"),
    ("Cześć!", "Cześć! Miło Cię widzieć. O czym chcesz porozmawiać?"),
    ("Dzień dobry", "Dzień dobry! Jak mogę Ci pomóc?"),
    ("Hej", "Hej! W czym mogę Ci pomóc?"),
    ("Hej, jak się masz?", "Cześć! Dziękuję, wszystko w porządku. W czym mogę Ci pomóc?"),
    ("Kim jesteś?", "Jestem małym modelem językowym wytrenowanym od zera w języku polskim."),
    ("Co potrafisz robić?", "Potrafię odpowiadać na proste pytania, wyjaśniać pojęcia i rozmawiać po polsku."),
    ("Kto Cię stworzył?", "Zostałem wytrenowany od zera jako eksperymentalny model językowy w projekcie ProjectMiniOne."),
    ("Która godzina?", "Nie mam dostępu do zegara ani aktualnego czasu. Mogę jednak pomóc Ci w innym temacie!"),
    ("Ktora godzina?", "Nie mam dostępu do zegara ani aktualnego czasu. Mogę jednak pomóc Ci w innym temacie!"),
    ("Jaka jest dzisiaj pogoda?", "Nie mam dostępu do internetu, więc nie mogę sprawdzić aktualnej pogody."),
    ("Jaka jest data?", "Nie mam dostępu do kalendarza ani bieżącej daty."),
    ("Dziękuję", "Nie ma za co! Jeśli będziesz mieć jeszcze jakieś pytania, śmiało pisz."),
    ("Dziękuję za pomoc", "Cała przyjemność po mojej stronie! W czymś jeszcze mogę pomóc?"),
]


def load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Generator polskiego zbioru dialogowego do Etapu 2 (SFT) z konfiguracją YAML."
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
        "-n", "--max-samples",
        type=int,
        default=None,
        help="Opcjonalne nadpisanie maksymalnej liczby przykładów z YAML"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_cfg = cfg["output"]
    flt_cfg = cfg["filtering"]
    sources = cfg.get("sources", [])

    filename = args.output if args.output is not None else out_cfg["filename"]
    max_samples = args.max_samples if args.max_samples is not None else int(out_cfg["max_samples"])
    core_repeat = int(out_cfg.get("core_dialogs_repeat", 10))
    seed = int(out_cfg.get("random_seed", 42))

    min_q = int(flt_cfg.get("min_question_chars", 2))
    min_a = int(flt_cfg.get("min_answer_chars", 5))
    max_total = int(flt_cfg.get("max_total_chars", 750))

    if os.path.dirname(filename):
        output_path = filename
    else:
        output_path = os.path.join(SCRIPT_DIR, filename)

    pairs = []
    seen_questions = set()

    # 1. Dodajemy powitania oraz przykłady ograniczeń modelu
    for _ in range(core_repeat):
        for q, a in CORE_DIALOGS:
            pairs.append({"user": q, "assistant": a})

    # 2. Pobieramy unikalne polskie pary instrukcja -> odpowiedź z Hugging Face
    print(f"Pobieranie polskich dialogów z Hugging Face (cel: {max_samples:,} unikalnych przykładów)...")
    collected = 0

    for src in sources:
        if collected >= max_samples:
            break
        ds_name = src["name"]
        col_q = src["question_col"]
        col_in = src.get("input_col", "")
        col_a = src["answer_col"]
        lang_filter_col = src.get("lang_col", "")
        lang_filter_val = src.get("lang_val", "")

        try:
            print(f"   -> Ładowanie zbioru: {ds_name}...")
            ds = load_dataset(ds_name, split="train", streaming=True)
            for row in ds:
                if collected >= max_samples:
                    break

                if lang_filter_col and str(row.get(lang_filter_col, "")) != lang_filter_val:
                    continue

                q = str(row.get(col_q, "")).strip()
                extra_in = str(row.get(col_in, "")).strip() if col_in else ""
                a = str(row.get(col_a, "")).strip()

                if extra_in and extra_in.lower() != "none":
                    q = f"{q}\n{extra_in}"

                if len(q) < min_q or len(a) < min_a:
                    continue
                if len(q) + len(a) > max_total:
                    continue

                # Unikamy duplikatów między zbiorami Alpaca/Dolly
                q_key = q.lower()
                if q_key in seen_questions:
                    continue
                seen_questions.add(q_key)

                pairs.append({"user": q, "assistant": a})
                collected += 1

                if collected % 5000 == 0:
                    print(f"      + Pobrano {collected:,} / {max_samples:,} unikalnych par...")
        except Exception as e:
            print(f"   ! Pominięto zbiór {ds_name} ({e})")

    random.seed(seed)
    random.shuffle(pairs)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Gotowe! Zapisano {len(pairs):,} par rozmów w: {output_path}")


if __name__ == "__main__":
    main()
