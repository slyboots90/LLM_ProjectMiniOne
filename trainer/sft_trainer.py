import argparse
import json
import os
import yaml
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DEFAULT_CONFIG_PATH = os.path.join(SCRIPT_DIR, "sft_parameters.yaml")


def resolve_project_path(path_value: str) -> str:
    if os.path.isabs(path_value):
        return path_value
    return os.path.normpath(os.path.join(PROJECT_ROOT, path_value))


def load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_sft_dataset(jsonl_path: str, tokenizer, max_length: int, fmt_cfg: dict) -> Dataset:
    if not os.path.isfile(jsonl_path):
        raise FileNotFoundError(f"Nie znaleziono pliku z danymi SFT: {jsonl_path}")

    user_prefix = fmt_cfg.get("user_prefix", "<|user|>\n")
    eos_token = fmt_cfg.get("eos_token", "</s>")
    assistant_prefix = fmt_cfg.get("assistant_prefix", "\n<|assistant|>\n")

    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            prompt = f"{user_prefix}{item['user']}{eos_token}{assistant_prefix}"
            answer = f"{item['assistant']}{eos_token}"

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

            input_ids = (prompt_ids + answer_ids)[:max_length]
            # Maskujemy prompt użytkownika (-100), aby model uczył się wyłącznie odpowiedzi asystenta
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]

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

    if not records:
        raise ValueError("Zbiór danych SFT jest pusty po przetworzeniu. Sprawdź format pliku .jsonl.")

    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser(description="Etap 2 (SFT): Douczanie modelu bazowego do rozmowy.")
    parser.add_argument(
        "-c", "--config",
        default=DEFAULT_CONFIG_PATH,
        help=f"Ścieżka do pliku konfiguracyjnego YAML (domyślnie: {DEFAULT_CONFIG_PATH})"
    )
    parser.add_argument("-m", "--model", default=None, help="Opcjonalne nadpisanie ścieżki modelu bazowego")
    parser.add_argument("-d", "--data", default=None, help="Opcjonalne nadpisanie ścieżki do pliku .jsonl")
    parser.add_argument("-o", "--output", default=None, help="Opcjonalne nadpisanie katalogu wyjściowego")
    parser.add_argument("--epochs", type=int, default=None, help="Opcjonalne nadpisanie liczby epok")
    parser.add_argument("--lr", type=float, default=None, help="Opcjonalne nadpisanie learning_rate")
    args = parser.parse_args()

    cfg = load_config(args.config)
    path_cfg = cfg["paths"]
    fmt_cfg = cfg["format"]
    trn_cfg = cfg["training"]

    base_model_dir = args.model if args.model is not None else resolve_project_path(path_cfg["base_model_dir"])
    data_file = args.data if args.data is not None else resolve_project_path(path_cfg["data_file"])
    output_dir = args.output if args.output is not None else resolve_project_path(path_cfg["output_dir"])
    tmp_dir = resolve_project_path(path_cfg.get("output_tmp_dir", "wyniki_sft_tmp"))

    epochs = args.epochs if args.epochs is not None else int(trn_cfg["epochs"])
    learning_rate = args.lr if args.lr is not None else float(trn_cfg["learning_rate"])

    cpu_threads = os.cpu_count() or 8
    torch.set_num_threads(cpu_threads)

    print(f"1/3 Wczytywanie modelu bazowego z: {base_model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir)
    model = AutoModelForCausalLM.from_pretrained(base_model_dir)
    max_length = getattr(model.config, "max_position_embeddings", 256)

    print(f"2/3 Przygotowanie zbioru dialogów z: {data_file} (max_length={max_length})...")
    train_dataset = build_sft_dataset(data_file, tokenizer, max_length, fmt_cfg)
    print(f"Liczba przykładów treningowych: {len(train_dataset):,}")

    batch_size = int(trn_cfg["batch_size"])
    grad_accum = int(trn_cfg["gradient_accumulation_steps"])
    steps_per_epoch = max(1, len(train_dataset) // (batch_size * grad_accum))
    warmup_steps = int(steps_per_epoch * epochs * float(trn_cfg["warmup_ratio"]))

    training_args = TrainingArguments(
        output_dir=tmp_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=float(trn_cfg["weight_decay"]),
        logging_steps=int(trn_cfg["logging_steps"]),
        save_strategy=trn_cfg["save_strategy"],
        save_steps=int(trn_cfg["save_steps"]),
        save_total_limit=int(trn_cfg["save_total_limit"]),
        use_cpu=bool(trn_cfg["use_cpu"]),
    )

    print(f"3/3 Rozpoczynam douczanie SFT na {cpu_threads} wątkach CPU...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()

    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    print(f"Gotowe! Model czatowy zapisany w: {output_dir}")


if __name__ == "__main__":
    main()
