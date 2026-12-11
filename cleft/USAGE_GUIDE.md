# `cleft/awesome_cleft_pipeline.py` — Usage Guide

End-to-end English–Malayalam cross-lingual focus projection, clefting/fronting, and bidirectional alignment verification pipeline.

---

## 1. Quick Start

Run from the project root (`D:\Savio Shaju\Prosody Transfer`):

```powershell
python cleft/awesome_cleft_pipeline.py `
  --en "Raman gave Krishnan two books yesterday." `
  --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." `
  --en_focus "Raman" `
  --aligner morpho
```

---

## 2. Alignment Engines (`--aligner` / `-a`)

| Value | Engine | Description |
| :--- | :--- | :--- |
| `morpho` *(default)* | **Morpho-SimAlign** | Morphological normalization + SimAlign + phrase chunking (`--aligner_method` applies). |
| `syntactic` | **Morpho-SimAlign (Syntactic)** | Uses the `MorphoSimAligner` path with standalone phrase chunking. |
| `awesome` | **Awesome-Aligner** | `bert-base-multilingual-cased` (Layer 8) bidirectional alignment (`AwesomeAlignerWrapper`). |
| `simalign` | **SimAlign** | Pure neural SimAlign (`SimAlignerWrapper`; configured via `--aligner_model` and `--aligner_method`). |
| `llm` | **LLM Aligner** | Standalone LLM word/phrase aligner (`LLMAlignerWrapper`). Defaults to **Gemini**; configurable via `--llm_provider`. |

---

## 3. All CLI Parameters & Possible Values

| Flag | Short / Aliases | Default | Possible Values / Notes |
| :--- | :--- | :--- | :--- |
| `--en` | `-e` | `"Father bought a book in the garden yesterday."` | English source sentence. |
| `--ml` | — | `""` | Existing Malayalam parallel sentence. If omitted, MT is invoked using `-m`. |
| `--mt` | `-m`, `--model` | `""` (→ `"k"`) | MT model when `--ml` is omitted: `"b"` / `"bhashaverse"` or `"k"` / `"krutrim"`. (Can also accept a Malayalam sentence directly.) |
| `--en_focus` | `-ef` | `"Father"` | English focus word or phrase (e.g., `"Raman"`, `"two books"`). |
| `--ml_focus` | `-mf` | `""` | Malayalam focus word/phrase. When provided, bypasses EN→ML alignment projection. |
| `--op` | `-o` | `"CLEFT"` | `"CLEFT"`, `"FRONTING"` |
| `--aligner` | `-a` | `"morpho"` | `"morpho"`, `"syntactic"`, `"awesome"`, `"simalign"`, `"llm"` |
| `--llm_provider` | — | `""` (→ `LLM_PROVIDER` or `"gemini"`) | `""`, `"gemini"`, `"ollama"`, `"openai"` *(used when `--aligner llm`)*. |
| `--aligner_model` | — | `""` | Model ID for the aligner:<br>• Neural (`morpho`/`simalign`/`awesome`): `"bert-base-multilingual-cased"` (default), `"xlm-roberta-base"`<br>• `gemini`: `"gemini-3.5-flash-lite"` (default)<br>• `ollama`: `"qwen3"` (default), `"qwen3:4b"`<br>• `openai`: `"qwen/qwen3-8b"` (default) |
| `--aligner_method` | — | `"itermax"` | `"itermax"`, `"argmax"`, `"match"` *(for `simalign` / `morpho`)*. |
| `--focus_role` | `-fr` | `""` (heuristic) | `""`, `"ADVERB"`, `"ADVERBIAL"`, `"TEMPORAL"`, `"MANNER"`, `"DIRECT_OBJECT"`, `"OBJECT"`, `"DO"`, `"ACCUSATIVE"`, `"PATIENT"`, `"VERB"`, `"FINITE_VERB"`, `"PREDICATE"`, `"VP"`, `"ACTION"`, `"SUBJECT"`, `"ADJECTIVE"`, `"PP"`, `"NP"`, `"INFORMATION"` |
| `--output` | `-out` | `"output.txt"` | Path to write the pipeline report. |

---

## 4. Environment Variables (for `--aligner llm`)

API keys and provider defaults are loaded securely from environment variables:

| Variable | Purpose |
| :--- | :--- |
| `GEMINI_API_KEY` *(or `GOOGLE_API_KEY`)* | Required when `--llm_provider gemini` (default for `--aligner llm`). |
| `GEMINI_MODEL` | Optional default Gemini model override (default: `gemini-3.5-flash-lite`). |
| `LLM_PROVIDER` | Default LLM provider (`gemini`, `ollama`, `openai`) when `--llm_provider` is omitted. |
| `LLM_MODEL` | Default model override across LLM providers. |
| `OLLAMA_HOST` / `OLLAMA_MODEL` | Ollama server URL (default `http://localhost:11434`) and model (default `qwen3`). |
| `OPENAI_API_KEY` *(or `LLM_API_KEY`)* / `OPENAI_BASE_URL` | Credentials and endpoint for OpenAI-compatible servers (LM Studio, OpenRouter, Groq, vLLM). |

---

## 5. Examples

### Morpho-SimAlign (Default)
```powershell
python cleft/awesome_cleft_pipeline.py --en "Raman gave Krishnan two books yesterday." --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." --en_focus "two books" --aligner morpho
```

### Awesome-Align / SimAlign
```powershell
python cleft/awesome_cleft_pipeline.py --en "Raman gave Krishnan two books yesterday." --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." --en_focus "Raman" --aligner awesome
python cleft/awesome_cleft_pipeline.py --en "Raman gave Krishnan two books yesterday." --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." --en_focus "Raman" --aligner simalign --aligner_model "xlm-roberta-base" --aligner_method "itermax"
```

### LLM Aligner — Gemini (Default Provider)
```powershell
$env:GEMINI_API_KEY="YOUR_FREE_GEMINI_API_KEY"
python cleft/awesome_cleft_pipeline.py --en "Raman gave Krishnan two books yesterday." --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." --en_focus "Raman" --aligner llm
```

### LLM Aligner — Local Ollama (`qwen3`)
```powershell
python cleft/awesome_cleft_pipeline.py --en "Raman gave Krishnan two books yesterday." --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." --en_focus "Raman" --aligner llm --llm_provider ollama --aligner_model qwen3
```

### Direct Malayalam Focus (Skip EN→ML Focus Projection)
```powershell
python cleft/awesome_cleft_pipeline.py --en "Raman gave Krishnan two books yesterday." --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." --ml_focus "രാമൻ"
```

### Preverbal Focus Fronting Instead of Clefting
```powershell
python cleft/awesome_cleft_pipeline.py --en "Raman gave Krishnan two books yesterday." --ml "രാമൻ ഇന്നലെ കൃഷ്ണന് രണ്ട് പുസ്തകം കൊടുത്തു." --en_focus "yesterday" --focus_role ADVERB --op FRONTING
```
