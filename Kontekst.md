# Kontekst projektu: Własny model LLM od zera w Ollamie (Aktualizacja: 29.11.2026)

## 1. Środowisko i sprzęt
- System: Fedora Linux (Python 3.15, 8 wątków CPU)
- GPU: AMD Radeon Vega 11 (inferencja w Ollamie działa 100% GPU przez Vulkan)
- Konfiguracja usługi `/etc/systemd/system/ollama.service.d/override.conf`:
  - `OLLAMA_VULKAN=1`
  - `OLLAMA_IGPU_ENABLE=1`
  - `OLLAMA_ORIGINS=*` (zezwolenie dla wtyczki Page Assist w Chrome)
- Katalog główny projektu: `~/Projects/llms-workspace/ProjectMiniOne`
- Środowisko Python: `source venv/bin/activate` (pakiety: `torch`, `transformers`, `tokenizers`, `datasets`, `pyyaml`)
- **GitHub:** `slyboots90/LLM_ProjectMiniOne` (gałąź `main`, pliki środowiskowe i modele wykluczone przez `.gitignore`).

## 2. Aktualna struktura plików projektu
```text
ProjectMiniOne/
├── agent/                                   # Autonomiczny agent ciągłego uczenia (Continual Learning)
├── venv/                                    # Środowisko wirtualne Python
├── models/                                  # Wszystkie wytrenowane modele i pliki .gguf
│   ├── model1/
│   ├── model2/
│   ├── model3/                              # Wytrenowany model bazowy (20.45M param., ~30h nauki)
│   ├── model3.gguf
│   ├── model3-chat/                         # Model czatowy po Etapie 2 (SFT)
│   └── model3-chat.gguf                     # (Do wygenerowania po zakończeniu SFT)
├── trainer/                                 # Skrypty trenujące oraz ich konfiguracje YAML
│   ├── trainer.py                           # Skrypt pre-treningu (Etap 1)
│   ├── parameters.yaml                      # Parametry pre-treningu (Etap 1)
│   ├── sft_trainer.py                       # Skrypt douczania czatowego (Etap 2 - SFT)
│   └── sft_parameters.yaml                  # Parametry douczania SFT (Etap 2)
├── daneDoNauki/
│   ├── mixWikiLektury/
│   │   ├── dataGen.py                       # Generator korpusu (50% literatura + 50% Wikipedia PL)
│   │   ├── params.yaml                      # Konfiguracja pobierania danych do Etapu 1
│   │   ├── korpus_pl.txt                    # Korpus tekstowy (~60 MB)
│   │   └── Readme.txt
│   └── SupervisedFineTuning/
│       └── chatSFTmodel3/
│           ├── chatGen.py                   # Generator polskich dialogów (user -> assistant)
│           ├── params.yaml                  # Konfiguracja generatora dialogów
│           └── chat_pl.jsonl                # Wygenerowany zbiór 10 275 par rozmów do Etapu 2
├── Modelfile                                # Przepis importu modelu bazowego do Ollamy
├── Modelfile-chat                           # Przepis importu modelu czatowego do Ollamy
├── Readme.txt                               # Główna instrukcja projektu krok po kroku
└── kontekst.md                              # Ten plik kontekstowy
```

## 3. Co już zostało zrobione
- **Etap 1 (Pre-trening modelu bazowego `models/model3`) — UKOŃCZONY:**
  - Wygenerowano ~60 MB korpusu (`daneDoNauki/mixWikiLektury/korpus_pl.txt`).
  - Wytrenowano od zera model `LlamaForCausalLM` (~20,45M parametrów, 8 warstw, `hidden_size=384`, `vocab_size=8192`, `block_size=256`, ~30h na 8 wątkach CPU).
  - Potwierdzono w Pythonie (`transformers`), że `models/model3` poprawnie generuje polskie zdania.
  - Zaktualizowano `Modelfile` (`TEMPLATE "{{ .Prompt }}"`), aby Ollama nie dodawała ukrytych tagów czatu do modelu bazowego.
- **Etap 2 (Douczanie czatowe SFT `models/model3-chat`) — W TOKU / URUCHOMIONY:**
  - Wygenerowano **10 275 par rozmów** (`daneDoNauki/SupervisedFineTuning/chatSFTmodel3/chat_pl.jsonl`) ze zbiorów `s3nh/alpaca-dolly-instruction-only-polish`, `Lajonbot/alpaca-dolly-chrisociepa-instruction-only-polish` oraz powielonych (25x) bazowych powitań (`CORE_DIALOGS`).
  - Uruchomiono skrypt `trainer/sft_trainer.py` na `10 274` przykładach (3 epoki, `lr=5e-5`, maskowanie promptu użytkownika `labels=-100`, `output_dir="models/model3-chat"`).

- **Autonomiczny Agent Ciągłego Uczenia (`agent/learning_agent.py`) [AKTYWNY W TLE]:**
   - Usługa `systemd --user` uruchamiana 4 razy na dobę co 6 godzin (limit 2h, niski priorytet CPU).
   - Pobiera nowe artykuły z Wikipedii/Wikiźródeł PL oraz dialogi SFT, stosuje *Experience Replay* (proporcja 75%/25%), weryfikuje jakość przez *Quality Gate* i publikuje `model3-chat-auto` w Ollamie.

## 4. Następne kroki do wykonania po zakończeniu douczania SFT
1. **Konwersja `models/model3-chat` do formatu GGUF:**
   ```bash
   python ../llama.cpp/convert_hf_to_gguf.py ./models/model3-chat --outfile ./models/model3-chat.gguf --outtype f16
   ```
   *(Wymaga poprawki `return "default"` w `llama.cpp/conversion/base.py` dla własnego tokenizera BPE).*
2. **Import i uruchomienie w Ollamie (`Modelfile-chat`):**
   ```bash
   ollama create model3-chat -f Modelfile-chat
   ollama run model3-chat "Cześć, kim jesteś?"
   ```
3. **Test we wtyczce Page Assist (Chrome):**
   - Odświeżyć kartę Page Assist (`F5`), wybrać model `model3-chat:latest` i przetestować konwersację (w razie potrzeby dostroić `temperature`, `repeat_penalty` lub rozbudować zestaw `CORE_DIALOGS` w `chatGen.py`).


1. **Monitoring agenta:** Analiza logów (`agent/agent.log`), historii `agent/agent_state.json` oraz testy w Ollamie (`model3-chat-auto`).
2. **Przygotowanie `model4` (kontekst `512` tokenów):** Aktualizacja parametrów (`max_position_embeddings: 512`, `block_size: 512`), usunięcie tabel Wiki oraz filtrowanie powtarzalnych kalek językowych ze zbiorów SFT
