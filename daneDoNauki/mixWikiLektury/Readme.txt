# DaneDoNauki — Generator polskiego korpusu treningowego

Narzędzie do automatycznego pobierania, czyszczenia i łączenia polskich tekstów z dwóch źródeł (**Wolne Lektury** oraz **polska Wikipedia**) w jeden plik gotowy do treningu modelu LLM od zera.

---

## 1. Struktura katalogu

```text
DaneDoNauki/
├── dataGen.py       # Główny skrypt pobierający i mieszający dane
├── parms.yaml       # Plik konfiguracyjny (rozmiar, proporcje, filtry)
├── korpus_pl.txt    # Wygenerowany plik wynikowy z tekstem (powstaje po uruchomieniu)
└── README.md        # Ten plik
```

---

## 2. Konfiguracja (`parms.yaml`)

Przed uruchomieniem skryptu możesz dostosować parametry w pliku `parms.yaml`:

- **`total_size_mb`** *(domyślnie `30.0`)* — docelowy rozmiar wynikowego pliku tekstowego w megabajtach.
- **`wolne_lektury_ratio`** *(domyślnie `0.5`)* — proporcja między literaturą a Wikipedią:
  - `0.5` — 50% Wolne Lektury + 50% polska Wikipedia (zalecany miks),
  - `1.0` — 100% Wolne Lektury,
  - `0.0` — 100% polska Wikipedia.
- **`filename`** *(domyślnie `"korpus_pl.txt"`)* — nazwa pliku wyjściowego zapisywanego bezpośrednio w folderze `DaneDoNauki/`.
- **`book_kind`** *(domyślnie `"Epika"`)* — gatunek literacki pobierany z Wolnych Lektur (`"Epika"`, `"Liryka"`, `"Dramat"` lub `"all"`).

---

## 3. Uruchomienie skryptu

1. Upewnij się, że masz aktywne środowisko wirtualne Pythona z głównego katalogu projektu:
   ```bash
   cd ~/Projects/llms-workspace/ProjectMiniOne
   source venv/bin/activate
   ```

2. Uruchom skrypt bez dodatkowych argumentów (wczyta ustawienia z `parms.yaml` i zapisze plik `DaneDoNauki/korpus_pl.txt`):
   ```bash
   python3 DaneDoNauki/dataGen.py
   ```
   *(Skrypt można również uruchomić bezpośrednio z wnętrza folderu `DaneDoNauki` poleceniem `python3 dataGen.py`).*

### Opcjonalne flagi z linii poleceń

Możesz tymczasowo nadpisać ustawienia z pliku YAML bezpośrednio przy uruchamianiu:

- **Zmiana rozmiaru pliku (np. szybka próbka 5 MB):**
  ```bash
  python3 DaneDoNauki/dataGen.py -s 5
  ```
- **Zmiana nazwy pliku wynikowego:**
  ```bash
  python3 DaneDoNauki/dataGen.py -o test_5mb.txt -s 5
  ```
- **Użycie innego pliku konfiguracyjnego:**
  ```bash
  python3 DaneDoNauki/dataGen.py -c DaneDoNauki/inna_konfiguracja.yaml
  ```

---

## 4. Użycie wygenerowanych danych w treningu modelu

Po zakończeniu pobierania przekaż ścieżkę do wygenerowanego pliku skryptowi `trainer.py` w głównym katalogu projektu:

```bash
python3 trainer.py -i DaneDoNauki/korpus_pl.txt -o ./model-pl-v1
```
