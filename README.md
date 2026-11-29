# ProjectMiniOne — Własny model LLM od zera w Ollamie

Kompletny przewodnik krok po kroku: od przygotowania danych i treningu sieci neuronowej (`LlamaForCausalLM`) od zera w PyTorch, przez konwersję do formatu GGUF, aż po uruchomienie modelu na GPU (AMD Radeon Vega 11 / Vulkan) w Ollamie i przeglądarce Chrome.

---

## 1. Wymagania i przygotowanie środowiska

1. Przejdź do katalogu projektu i aktywuj środowisko wirtualne Pythona:
   ```bash
   cd ~/Projects/llms-workspace/ProjectMiniOne
   source venv/bin/activate
   ```

2. Upewnij się, że masz zainstalowane wszystkie wymagane pakiety Pythona (w tym `pyyaml` do obsługi pliku konfiguracyjnego):
   ```bash
   pip install torch transformers tokenizers datasets pyyaml
   ```

3. Struktura plików w katalogu roboczym powinna wyglądać następująco:
   ```text
   ProjectMiniOne/
   ├── venv/               # Środowisko wirtualne Python
   ├── trainer.py          # Skrypt trenujący tokenizer oraz sieć neuronową
   ├── parameters.yaml     # Konfiguracja architektury i hiperparametrów
   ├── dane_trening.txt    # Plik tekstowy z korpusem do nauki
   ├── Modelfile           # Instrukcja importu modelu do Ollamy
   └── README.md           # Ten plik
   ```

---

## 2. Konfiguracja parametrów (`parameters.yaml`)

Przed uruchomieniem treningu otwórz plik `parameters.yaml` i dopasuj ustawienia do wielkości swojego pliku tekstowego:

- **Dla małych plików testowych (< 100 KB):**
  - `vocab_size: 1024`
  - `hidden_size: 128`, `intermediate_size: 256`, `num_hidden_layers: 4`, `num_attention_heads: 4`
  - `block_size: 128`, `max_position_embeddings: 128`
- **Dla większego zbioru tekstów (kilka MB lektur / artykułów — Etap 1):**
  - `vocab_size: 8192`
  - `hidden_size: 384`, `intermediate_size: 1024`, `num_hidden_layers: 6`, `num_attention_heads: 6`
  - `block_size: 256`, `max_position_embeddings: 256`

> **Ważne:** Zachowaj reguły oznaczone w pliku YAML jako `[ZALEŻNA]` oraz nie zmieniaj tokenów specjalnych (`[STAŁA]`).

---

## 3. Trening tokenizera i modelu od zera

Uruchom skrypt `trainer.py`, wskazując plik wejściowy z tekstem (`-i`) oraz folder docelowy (`-o`), w którym zostanie zapisany gotowy model HuggingFace:

```bash
python trainer.py -i dane_trening.txt -o ./gotowy-model
```

Opcjonalne flagi:
- `-c inna_konfiguracja.yaml` — użycie innego pliku konfiguracyjnego zamiast domyślnego `parameters.yaml`.
- `--epochs 10` — nadpisanie liczby epok z pliku YAML bezpośrednio z terminala.

Po zakończeniu skrypt zapisze w katalogu `./gotowy-model` m.in. wagi sieci (`model.safetensors`), konfigurację (`config.json`) oraz pliki własnego tokenizera (`tokenizer.json`, `tokenizer_config.json`).

---

## 4. Konwersja modelu do formatu GGUF (`llama.cpp`)

Aby uruchomić model w Ollamie, należy przekonwertować go z formatu HuggingFace na pojedynczy plik `.gguf`.

1. Uruchom skrypt konwertujący z lokalnego repozytorium `llama.cpp` (zawierającego poprawkę `return "default"` w `get_vocab_base_pre` dla własnych tokenizerów BPE):
   ```bash
   python ../llama.cpp/convert_hf_to_gguf.py ./gotowy-model --outfile ./model.gguf --outtype f16
   ```
   *(Uwaga: dostosuj ścieżkę `../llama.cpp/` do lokalizacji swojego repozytorium `llama.cpp`).*

2. Sprawdź, czy w bieżącym katalogu powstał plik `model.gguf`.

---

## 5. Import i uruchomienie w Ollamie (GPU Vulkan)

1. Utwórz lub zaktualizuj plik `Modelfile` w katalogu projektu:
   ```dockerfile
   FROM ./model.gguf

   PARAMETER temperature 0.7
   PARAMETER top_p 0.9
   PARAMETER repeat_penalty 1.1
   PARAMETER stop "</s>"
   ```

2. Zarejestruj nowy model w Ollamie pod wybraną nazwą (np. `model-pl-v1`):
   ```bash
   ollama create model-pl-v1 -f Modelfile
   ```

3. Uruchom model w terminalu, aby przetestować generowanie tekstu:
   ```bash
   ollama run model-pl-v1
   ```

4. *(Opcjonalnie)* Zweryfikuj w osobnym oknie terminala, czy model działa w 100% na układzie graficznym AMD Radeon Vega 11 (Vulkan):
   ```bash
   ollama ps
   ```
   W kolumnie `PROCESSOR` powinna widnieć wartość `100% GPU`.

---

## 6. Dodanie i wybór modelu we wtyczce Chrome (Page Assist)

Dzięki zmiennej `OLLAMA_ORIGINS=*` ustawionej w konfiguracji usługi systemowej (`override.conf`), wtyczka **Page Assist** w przeglądarce Chrome automatycznie komunikuje się z lokalnym API Ollamy (`http://127.0.0.1:11434`).

1. **Otwórz Page Assist w Chrome** (kliknij ikonę wtyczki na pasku przeglądarki lub otwórz jej kartę czatu).
2. **Odśwież listę modeli:** Jeśli karta Page Assist była otwarta jeszcze przed wykonaniem `ollama create`, kliknij przycisk odświeżania strony (`F5`) lub wejdź w **Ustawienia (ikona koła zębatego) -> Ollama Settings** i kliknij **Save / Reload**, aby wtyczka pobrała zaktualizowaną listę z `ollama list`.
3. **Wybierz nowy model:** W głównym oknie czatu rozwiń listę modeli u góry ekranu (`Select a Model`) i wybierz swój model (np. `model-pl-v1:latest`).
4. **Wyłącz domyślny prompt systemowy (ważne przy modelu bazowym!):**
   - Jeśli model jest po samym pre-treningu (Etap 1 — uzupełnianie tekstu, bez treningu czatowego z Etapu 2), domyślne instrukcje systemowe wtyczki mogą zaburzać generowanie.
   - Wejdź w **Settings -> General Settings / System Prompt** lub kliknij ikonę ustawień bieżącej rozmowy i wyczyść pole *System Prompt* (zostaw puste), aby model bezpośrednio dopisywał ciąg dalszy wpisanego przez Ciebie początku zdania.

---

## 7. Szybka ściągawka — pełny cykl po zmianie danych lub parametrów

Gdy zaktualizujesz plik `dane_trening.txt` lub zmienisz ustawienia w `parameters.yaml`, wykonaj kolejno te 4 polecenia, a następnie odśwież kartę Page Assist w Chrome:

```bash
rm -rf ./gotowy-model ./wyniki_tmp ./model.gguf
python trainer.py -i dane_trening.txt -o ./gotowy-model
python ../llama.cpp/convert_hf_to_gguf.py ./gotowy-model --outfile ./model.gguf --outtype f16
ollama create model-pl-v1 -f Modelfile
```

