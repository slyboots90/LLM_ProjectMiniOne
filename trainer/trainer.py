import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import yaml
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from transformers import (
    PreTrainedTokenizerFast,
    LlamaConfig,
    LlamaForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset


_WORKER_TOKENIZER = None


def _init_worker(tokenizer_dir: str):
    global _WORKER_TOKENIZER
    _WORKER_TOKENIZER = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir)


def _tokenize_chunk(lines: list[str]) -> list[int]:
    texts = [t + "\n" for t in lines if t.strip()]
    if not texts:
        return []
    encoded = _WORKER_TOKENIZER(texts, add_special_tokens=False)["input_ids"]
    return [tok for seq in encoded for tok in seq]


def load_config(config_path: str) -> dict:
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Trening miniaturowego modelu Llama od zera z konfiguracją w YAML."
    )
    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Ścieżka do pliku tekstowego z danymi treningowymi"
    )
    parser.add_argument(
        "-o", "--output",
        required=True,
        help="Ścieżka do katalogu wyjściowego dla wytrenowanego modelu"
    )
    parser.add_argument(
        "-c", "--config",
        default="parameters.yaml",
        help="Ścieżka do pliku konfiguracyjnego YAML (domyślnie: parameters.yaml)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Opcjonalne nadpisanie liczby epok z pliku parameters.yaml"
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Nie znaleziono pliku treningowego: {args.input}")

    cfg = load_config(args.config)
    tok_cfg = cfg["tokenizer"]
    mod_cfg = cfg["model"]
    ds_cfg = cfg["dataset"]
    trn_cfg = cfg["training"]

    # Wykorzystanie wielu rdzeni CPU w PyTorch podczas pętli treningowej
    cpu_threads = os.cpu_count() or 4
    torch.set_num_threads(cpu_threads)

    epochs = args.epochs if args.epochs is not None else trn_cfg["epochs"]
    os.makedirs(args.output, exist_ok=True)

    # 1. Trening własnego tokenizera od zera (BPE)
    print(f"1/4 Tworzenie tokenizera (vocab_size={tok_cfg['vocab_size']}) na podstawie: {args.input}...")
    special_tokens = [
        tok_cfg["unk_token"],
        tok_cfg["bos_token"],
        tok_cfg["eos_token"],
        tok_cfg["pad_token"],
    ]

    raw_tokenizer = Tokenizer(models.BPE(unk_token=tok_cfg["unk_token"]))
    raw_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw_tokenizer.decoder = decoders.ByteLevel()

    trainer_tok = trainers.BpeTrainer(
        vocab_size=tok_cfg["vocab_size"],
        special_tokens=special_tokens
    )
    raw_tokenizer.train([args.input], trainer_tok)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        unk_token=tok_cfg["unk_token"],
        bos_token=tok_cfg["bos_token"],
        eos_token=tok_cfg["eos_token"],
        pad_token=tok_cfg["pad_token"],
    )
    tokenizer.save_pretrained(args.output)

    # 2. Definicja architektury Llama od zera (losowe wagi)
    print("2/4 Budowanie sieci neuronowej Llama...")
    config = LlamaConfig(
        vocab_size=tok_cfg["vocab_size"],
        hidden_size=mod_cfg["hidden_size"],
        intermediate_size=mod_cfg["intermediate_size"],
        num_hidden_layers=mod_cfg["num_hidden_layers"],
        num_attention_heads=mod_cfg["num_attention_heads"],
        max_position_embeddings=mod_cfg["max_position_embeddings"],
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = LlamaForCausalLM(config)
    print(f"Liczba parametrów modelu: {model.num_parameters():,}")

    # 3. Wieloprocesowa tokenizacja i pakowanie tekstów w bloki
    block_size = ds_cfg["block_size"]
    num_workers = max(1, int(ds_cfg.get("preprocessing_workers", 4)))
    print(f"3/4 Wieloprocesowa tokenizacja ({num_workers} procesy) i pakowanie w bloki...")

    with open(args.input, "r", encoding="utf-8") as f:
        lines = f.readlines()

    chunk_size = max(1, len(lines) // (num_workers * 4))
    chunks = [lines[i : i + chunk_size] for i in range(0, len(lines), chunk_size)]

    all_token_ids = []
    if num_workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_worker,
            initargs=(args.output,),
        ) as executor:
            for chunk_ids in executor.map(_tokenize_chunk, chunks):
                all_token_ids.extend(chunk_ids)
    else:
        _init_worker(args.output)
        for chunk in chunks:
            all_token_ids.extend(_tokenize_chunk(chunk))

    total_length = (len(all_token_ids) // block_size) * block_size
    if total_length == 0:
        raise ValueError(
            f"Plik treningowy ma za mało tokenów ({len(all_token_ids)}) "
            f"dla ustawionego block_size={block_size}. Zmniejsz block_size w parameters.yaml."
        )

    blocks = [
        all_token_ids[i : i + block_size]
        for i in range(0, total_length, block_size)
    ]

    train_dataset = Dataset.from_dict({"input_ids": blocks})
    print(f"Liczba bloków treningowych ({block_size} tokenów każdy): {len(train_dataset):,}")

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # 4. Pętla treningowa
    print(f"4/4 Rozpoczynam trening na {cpu_threads} wątkach CPU...")
    steps_per_epoch = max(
        1,
        len(train_dataset) // (trn_cfg["batch_size"] * trn_cfg["gradient_accumulation_steps"]),
    )
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * float(trn_cfg["warmup_ratio"]))

    training_args = TrainingArguments(
        output_dir=trn_cfg["output_tmp_dir"],
        num_train_epochs=epochs,
        per_device_train_batch_size=trn_cfg["batch_size"],
        gradient_accumulation_steps=trn_cfg["gradient_accumulation_steps"],
        learning_rate=float(trn_cfg["learning_rate"]),
        warmup_steps=warmup_steps,
        weight_decay=trn_cfg["weight_decay"],
        logging_steps=trn_cfg["logging_steps"],
        save_strategy=trn_cfg["save_strategy"],
        save_steps=trn_cfg["save_steps"],
        save_total_limit=trn_cfg["save_total_limit"],
        use_cpu=trn_cfg["use_cpu"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    trainer.train()

    print(f"Zapisywanie wytrenowanego modelu do: {args.output}...")
    model.save_pretrained(args.output)
    print(f"Gotowe! Model zapisany w {args.output}")


if __name__ == "__main__":
    main()
