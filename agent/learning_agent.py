import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import time
import yaml
import torch
from datasets import Dataset, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
CONFIG_PATH = os.path.join(SCRIPT_DIR, "agent_config.yaml")
STATE_PATH = os.path.join(SCRIPT_DIR, "agent_state.json")
LOG_PATH = os.path.join(SCRIPT_DIR, "agent.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("LearningAgent")

CORE_DIALOGS = [
    ("Cześć", "Cześć! W czym mogę Ci dzisiaj pomóc?"),
    ("Czesc", "Cześć! W czym mogę Ci dzisiaj pomóc?"),
    ("Cześć!", "Cześć! Miło Cię widzieć. O czym chcesz porozmawiać?"),
    ("Dzień dobry", "Dzień dobry! Jak mogę Ci pomóc?"),
    ("Hej", "Hej! W czym mogę Ci pomóc?"),
    ("Kim jesteś?", "Jestem małym modelem językowym rozwijanym automatycznie w projekcie ProjectMiniOne."),
    ("Co potrafisz robić?", "Potrafię odpowiadać na pytania, wyjaśniać pojęcia i rozmawiać po polsku."),
    ("Która godzina?", "Nie mam dostępu do zegara ani aktualnego czasu. Mogę jednak pomóc Ci w innym temacie!"),
    ("Ktora godzina?", "Nie mam dostępu do zegara ani aktualnego czasu. Mogę jednak pomóc Ci w innym temacie!"),
    ("Jaka jest dzisiaj pogoda?", "Nie mam dostępu do internetu, więc nie mogę sprawdzić aktualnej pogody."),
    ("Dziękuję", "Nie ma za co! Jeśli będziesz mieć jeszcze jakieś pytania, śmiało pisz."),
]


def resolve_path(rel_or_abs: str) -> str:
    if os.path.isabs(rel_or_abs):
        return rel_or_abs
    return os.path.normpath(os.path.join(PROJECT_ROOT, rel_or_abs))


def text_hash(text: str) -> str:
    return hashlib.md5(text.strip().encode("utf-8", errors="ignore")).hexdigest()


def load_state() -> dict:
    if os.path.isfile(STATE_PATH):
        with open(STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "cycle_count": 0,
        "seen_hashes": [],
        "history": [],
    }


def save_state(state: dict):
    # Ograniczamy listę hashy do 250 000 najnowszych wpisów, aby plik JSON nie puchł w nieskończoność
    if len(state["seen_hashes"]) > 250000:
        state["seen_hashes"] = state["seen_hashes"][-250000:]
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def clean_wiki_text(text: str) -> str:
    for end_sec in ("\nZobacz też\n", "\nPrzypisy\n", "\nBibliografia\n", "\nLinki zewnętrzne\n"):
        if end_sec in text:
            text, _, _ = text.partition(end_sec)

    text = re.sub(r"\{\|[\s\S]*?\|\}", "", text)
    text = re.sub(r"\{\{[^}]*\}\}", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\[[^\]]{1,40}\]", "", text)

    cleaned_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if len(line) < 4:
            continue
        if line.startswith(("|", "!", "{", "}", "*", "#", ";", ":")):
            continue
        if any(attr in line for attr in ("class=", "style=", "rowspan=", "colspan=", "align=")):
            continue
        line = re.sub(r"\s{2,}", " ", line)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


class TimeLimitCallback(TrainerCallback):
    """Bezpiecznik przerywający trening przed przekroczeniem limitu czasu cyklu."""

    def __init__(self, deadline_ts: float, phase_name: str):
        self.deadline_ts = deadline_ts
        self.phase_name = phase_name

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() >= self.deadline_ts:
            log.warning(f"[{self.phase_name}] Osiągnięto limit czasu cyklu — bezpieczne zatrzymanie treningu.")
            control.should_training_stop = True
        return control


def collect_fresh_knowledge(target_mb: float, seen_set: set) -> tuple[list[str], list[str]]:
    target_bytes = int(target_mb * 1024 * 1024)
    half_bytes = target_bytes // 2
    texts = []
    new_hashes = []

    # 1. Świeże artykuły z polskiej Wikipedii
    log.info(f"Pobieranie nowej wiedzy z Wikipedii PL (cel: {half_bytes / (1024*1024):.2f} MB)...")
    try:
        ds_wiki = load_dataset("wikimedia/wikipedia", "20231101.pl", split="train", streaming=True)
        bytes_wiki = 0
        for row in ds_wiki:
            if bytes_wiki >= half_bytes:
                break
            raw = row.get("text", "")
            if len(raw) < 800:
                continue
            h = text_hash(raw[:300])
            if h in seen_set:
                continue
            cleaned = clean_wiki_text(raw)
            if len(cleaned) < 500:
                continue
            seen_set.add(h)
            new_hashes.append(h)
            texts.append(cleaned)
            bytes_wiki += len(cleaned.encode("utf-8"))
        log.info(f"   + Zebrano {bytes_wiki / (1024*1024):.2f} MB nowych artykułów z Wikipedii.")
    except Exception as e:
        log.error(f"Błąd pobierania Wikipedii: {e}")

    # 2. Świeże teksty literackie z polskich Wikiźródeł
    log.info(f"Pobieranie nowej literatury z Wikiźródeł PL (cel: {half_bytes / (1024*1024):.2f} MB)...")
    try:
        ds_lit = load_dataset("wikimedia/wikisource", "20231201.pl", split="train", streaming=True)
        bytes_lit = 0
        for row in ds_lit:
            if bytes_lit >= half_bytes:
                break
            raw = row.get("text", "")
            if len(raw) < 1200:
                continue
            h = text_hash(raw[:300])
            if h in seen_set:
                continue
            cleaned = clean_wiki_text(raw)
            if len(cleaned) < 800:
                continue
            seen_set.add(h)
            new_hashes.append(h)
            texts.append(cleaned)
            bytes_lit += len(cleaned.encode("utf-8"))
        log.info(f"   + Zebrano {bytes_lit / (1024*1024):.2f} MB nowych tekstów literackich.")
    except Exception as e:
        log.error(f"Błąd pobierania literatury: {e}")

    return texts, new_hashes


def collect_fresh_sft(target_samples: int, replay_path: str, replay_ratio: float, core_repeat: int, seen_set: set) -> tuple[list[dict], list[str]]:
    new_pairs = []
    new_hashes = []

    sources = [
        ("s3nh/alpaca-dolly-instruction-only-polish", "instruction", "input", "output", "", ""),
        ("Lajonbot/alpaca-dolly-chrisociepa-instruction-only-polish", "instruction", "input", "output", "", ""),
        ("CohereForAI/aya_dataset", "inputs", "", "targets", "language", "Polish"),
    ]

    log.info(f"Pobieranie nowych par dialogowych SFT (cel: {target_samples} próbek)...")
    for ds_name, col_q, col_in, col_a, l_col, l_val in sources:
        if len(new_pairs) >= target_samples:
            break
        try:
            ds = load_dataset(ds_name, split="train", streaming=True)
            for row in ds:
                if len(new_pairs) >= target_samples:
                    break
                if l_col and str(row.get(l_col, "")) != l_val:
                    continue
                q = str(row.get(col_q, "")).strip()
                extra = str(row.get(col_in, "")).strip() if col_in else ""
                a = str(row.get(col_a, "")).strip()
                if extra and extra.lower() != "none":
                    q = f"{q}\n{extra}"
                if len(q) < 2 or len(a) < 5 or (len(q) + len(a)) > 750:
                    continue
                h = text_hash(q)
                if h in seen_set:
                    continue
                seen_set.add(h)
                new_hashes.append(h)
                new_pairs.append({"user": q, "assistant": a})
        except Exception as e:
            log.warning(f"Pominięto źródło SFT {ds_name}: {e}")

    log.info(f"   + Pobrano {len(new_pairs)} unikalnych nowych dialogów.")

    # Experience Replay: domieszka historycznych przykładów chroniąca przed zapominaniem
    replay_pairs = []
    if os.path.isfile(replay_path) and len(new_pairs) > 0:
        with open(replay_path, "r", encoding="utf-8") as f:
            all_old = [json.loads(line) for line in f if line.strip()]
        replay_count = int(len(new_pairs) * replay_ratio)
        if all_old and replay_count > 0:
            replay_pairs = random.sample(all_old, min(replay_count, len(all_old)))
            log.info(f"   + Dodano {len(replay_pairs)} historycznych przykładów (Experience Replay).")

    core_pairs = []
    for _ in range(core_repeat):
        for q, a in CORE_DIALOGS:
            core_pairs.append({"user": q, "assistant": a})

    combined = new_pairs + replay_pairs + core_pairs
    random.shuffle(combined)
    return combined, new_hashes


def build_lm_dataset(texts: list[str], tokenizer, block_size: int) -> Dataset:
    all_ids = []
    eos_id = tokenizer.eos_token_id
    for t in texts:
        ids = tokenizer(t, add_special_tokens=False)["input_ids"]
        if ids:
            all_ids.extend(ids)
            if eos_id is not None:
                all_ids.append(eos_id)

    blocks = []
    for i in range(0, len(all_ids) - block_size + 1, block_size):
        chunk = all_ids[i : i + block_size]
        blocks.append({"input_ids": chunk, "labels": list(chunk)})
    return Dataset.from_list(blocks)


def build_sft_dataset(pairs: list[dict], tokenizer, max_length: int) -> Dataset:
    records = []
    for item in pairs:
        prompt = f"<|user|>\n{item['user']}</s>\n<|assistant|>\n"
        answer = f"{item['assistant']}</s>"

        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

        input_ids = (p_ids + a_ids)[:max_length]
        labels = ([-100] * len(p_ids) + a_ids)[:max_length]

        if all(lbl == -100 for lbl in labels):
            continue

        pad_len = max_length - len(input_ids)
        attention_mask = [1] * len(input_ids) + [0] * pad_len
        input_ids = input_ids + [tokenizer.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len

        records.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        })
    return Dataset.from_list(records)


def run_quality_gate(model, tokenizer, prompts: list[str], min_chars: int) -> bool:
    log.info("Uruchamianie bramki jakości (Quality Gate)...")
    model.eval()
    passed = 0

    for p in prompts:
        formatted = f"<|user|>\n{p}</s>\n<|assistant|>\n"
        inputs = tokenizer(formatted, return_tensors="pt")
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=60,
                do_sample=True,
                temperature=0.6,
                top_p=0.85,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_tokens = out[0][prompt_len:]
        decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        log.info(f"   Test [{p}] -> {decoded!r}")

        # Odrzucamy puste odpowiedzi lub wycieki tabelek Wiki
        if len(decoded) >= min_chars and "wikitable" not in decoded and "|-" not in decoded:
            passed += 1

    success = passed >= max(1, len(prompts) - 1)
    log.info(f"Wynik bramki jakości: {passed}/{len(prompts)} zaliczonych (status: {'SUKCES' if success else 'ODRZUCONO'}).")
    return success


def deploy_to_ollama(model_dir: str, cfg: dict):
    paths = cfg["paths"]
    converter = resolve_path(paths["llama_cpp_converter"])
    gguf_path = resolve_path(paths["gguf_output_path"])
    modelfile_path = resolve_path(paths["modelfile_path"])
    ollama_name = paths["ollama_model_name"]

    log.info("Konwersja zaktualizowanego modelu do GGUF...")
    subprocess.run(
        [sys.executable, converter, model_dir, "--outfile", gguf_path, "--outtype", "f16"],
        check=True,
    )

    modelfile_content = f"""FROM {gguf_path}

TEMPLATE \"\"\"<|user|>
{{{{ .Prompt }}}}</s>
<|assistant|>
\"\"\"

PARAMETER temperature 0.6
PARAMETER top_p 0.85
PARAMETER top_k 40
PARAMETER repeat_penalty 1.15
PARAMETER stop "</s>"
PARAMETER stop "<|user|>"
"""
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    log.info(f"Aktualizacja modelu '{ollama_name}' w Ollamie...")
    subprocess.run(["ollama", "create", ollama_name, "-f", modelfile_path], check=True)
    log.info(f"Wdrożenie zakończone! Model '{ollama_name}' jest gotowy do użycia.")


def main():
    start_ts = time.time()
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    state = load_state()
    state["cycle_count"] += 1
    cycle_id = state["cycle_count"]
    seen_set = set(state["seen_hashes"])

    max_hours = float(cfg["schedule_and_limits"]["max_cycle_hours"])
    margin_min = float(cfg["schedule_and_limits"]["safety_margin_minutes"])
    total_budget_sec = (max_hours * 3600.0) - (margin_min * 60.0)

    # Dzielimy budżet czasu: 55% na nową wiedzę (Wikipedia + książki), 45% na SFT
    knowledge_deadline = start_ts + (total_budget_sec * 0.55)
    sft_deadline = start_ts + total_budget_sec

    log.info(f"================ START CYKLU UCZENIA #{cycle_id} ================")

    paths = cfg["paths"]
    active_dir = resolve_path(paths["active_model_dir"])
    backup_dir = resolve_path(paths["backup_model_dir"])
    initial_dir = resolve_path(paths["initial_model_dir"])

    source_model_dir = active_dir if os.path.isdir(active_dir) else initial_dir
    if not os.path.isdir(source_model_dir):
        raise FileNotFoundError(f"Brak modelu startowego: {source_model_dir}")

    # Kopia zapasowa przed modyfikacją wag
    if os.path.isdir(active_dir):
        if os.path.isdir(backup_dir):
            shutil.rmtree(backup_dir)
        shutil.copytree(active_dir, backup_dir)

    cpu_threads = os.cpu_count() or 8
    torch.set_num_threads(cpu_threads)

    log.info(f"Ładowanie modelu z: {source_model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(source_model_dir)
    model = AutoModelForCausalLM.from_pretrained(source_model_dir)
    max_len = getattr(model.config, "max_position_embeddings", 256)

    trn_cfg = cfg["training"]
    data_cfg = cfg["data_per_cycle"]

    # ETAP A: Douczanie wiedzą (Wikipedia + literatura)
    know_texts, know_hashes = collect_fresh_knowledge(float(data_cfg["new_knowledge_mb"]), seen_set)
    if know_texts:
        lm_ds = build_lm_dataset(know_texts, tokenizer, max_len)
        log.info(f"Etap A (Wiedza): {len(lm_ds)} bloków po {max_len} tokenów.")
        if len(lm_ds) > 0:
            lm_args = TrainingArguments(
                output_dir=os.path.join(SCRIPT_DIR, "tmp_know"),
                num_train_epochs=1,
                per_device_train_batch_size=int(trn_cfg["batch_size"]),
                gradient_accumulation_steps=int(trn_cfg["gradient_accumulation_steps"]),
                learning_rate=float(trn_cfg["knowledge_learning_rate"]),
                weight_decay=float(trn_cfg["weight_decay"]),
                logging_steps=25,
                save_strategy="no",
                use_cpu=True,
            )
            lm_trainer = Trainer(
                model=model,
                args=lm_args,
                train_dataset=lm_ds,
                callbacks=[TimeLimitCallback(knowledge_deadline, "Wiedza")],
            )
            lm_trainer.train()

    # ETAP B: Douczanie czatowe SFT z Experience Replay
    sft_pairs, sft_hashes = collect_fresh_sft(
        int(data_cfg["new_sft_samples"]),
        resolve_path(paths["replay_sft_file"]),
        float(data_cfg["replay_ratio"]),
        int(data_cfg["core_dialogs_repeat"]),
        seen_set,
    )
    if sft_pairs:
        sft_ds = build_sft_dataset(sft_pairs, tokenizer, max_len)
        log.info(f"Etap B (SFT + Replay): {len(sft_ds)} przykładów rozmów.")
        if len(sft_ds) > 0:
            sft_args = TrainingArguments(
                output_dir=os.path.join(SCRIPT_DIR, "tmp_sft"),
                num_train_epochs=2,
                per_device_train_batch_size=int(trn_cfg["batch_size"]),
                gradient_accumulation_steps=int(trn_cfg["gradient_accumulation_steps"]),
                learning_rate=float(trn_cfg["sft_learning_rate"]),
                weight_decay=float(trn_cfg["weight_decay"]),
                logging_steps=25,
                save_strategy="no",
                use_cpu=True,
            )
            sft_trainer = Trainer(
                model=model,
                args=sft_args,
                train_dataset=sft_ds,
                callbacks=[TimeLimitCallback(sft_deadline, "SFT")],
            )
            sft_trainer.train()

    # Bramka jakości przed wdrożeniem
    qg_cfg = cfg["quality_gate"]
    if run_quality_gate(model, tokenizer, qg_cfg["benchmark_prompts"], int(qg_cfg["min_response_chars"])):
        os.makedirs(active_dir, exist_ok=True)
        tokenizer.save_pretrained(active_dir)
        model.save_pretrained(active_dir)

        deploy_to_ollama(active_dir, cfg)

        state["seen_hashes"].extend(know_hashes)
        state["seen_hashes"].extend(sft_hashes)
        status = "DEPLOYED"
    else:
        log.warning("Bramka jakości odrzuciła model — przywracam kopię zapasową.")
        if os.path.isdir(backup_dir):
            if os.path.isdir(active_dir):
                shutil.rmtree(active_dir)
            shutil.copytree(backup_dir, active_dir)
        status = "REJECTED"

    elapsed_min = (time.time() - start_ts) / 60.0
    state["history"].append({
        "cycle": cycle_id,
        "status": status,
        "duration_min": round(elapsed_min, 1),
        "new_knowledge_docs": len(know_hashes),
        "new_sft_pairs": len(sft_hashes),
    })
    save_state(state)

    # Sprzątanie plików tymczasowych
    for tmp in ("tmp_know", "tmp_sft"):
        tmp_path = os.path.join(SCRIPT_DIR, tmp)
        if os.path.isdir(tmp_path):
            shutil.rmtree(tmp_path)

    log.info(f"================ KONIEC CYKLU #{cycle_id} ({elapsed_min:.1f} min, {status}) ================")


if __name__ == "__main__":
    main()
