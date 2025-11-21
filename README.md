# Résumé Express – Humain vs IA

*A bilingual "Human vs AI" summarization game for retail exhibitions*

**Adservio build sovereign, aligned, responsible and frugal AI.**

---

## Overview

This Streamlit application creates an engaging "Human vs AI" game for exhibition stands. Visitors:

1. See a short Wikipedia text for a few seconds
2. Write their own summary from memory
3. Compare their summary with an AI-generated summary
4. Reveal the original text to see who did better

The app is fully **bilingual** (French/English) and designed for **live demonstrations** at retail expos like Porte de Versailles.

### Key Features

- **Bilingual interface**: French and English with instant language switching
- **Two-pass AI summarization**: Guarantees high-quality, consistent summaries even with small models
- **Local LLM execution**: Uses Ollama to run models locally (no external API calls)
- **Online & Offline modes**: Fetch live Wikipedia content or use pre-built corpus
- **Multiple model support**: Granite (default), Llama, DeepSeek, Mistral
- **Dark theme**: Professional exhibition-ready interface
- **Always-visible branding**: Adservio logo and motto displayed at all times

---

## Quick Start

### Prerequisites

- **Conda** or **Python 3.11+**
- **Ollama** installed and running (see [ollama.com](https://ollama.com))

### Installation

1. **Clone or download this repository**

2. **Create and activate the conda environment:**

```bash
conda env create -f environment.yaml
conda activate retail-summarizer
```

3. **Install dependencies (if needed):**

```bash
pip install -r requirements.txt
```

4. **Pull required Ollama models:**

```bash
# Minimum (default model)
ollama pull granite3.1-moe:3b

# Optional alternatives
ollama pull llama3:latest
ollama pull deepseek-r1:14b
ollama pull mistral:latest
```

5. **Generate offline corpus (recommended for exhibition use):**

```bash
# French corpus (300 excerpts)
python scripts/build_offline_corpus.py build --lang fr --n 300

# English corpus (300 excerpts)
python scripts/build_offline_corpus.py build --lang simple --n 300
```

6. **Start the application:**

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Configuration

### Models (`config/models.json`)

Define available LLM models for Ollama. Each model needs:

- `id`: Unique identifier
- `label`: Display name in UI
- `ollama_name`: Exact Ollama model name (e.g., `granite3.1-moe:3b`)
- `description`: User-friendly description

The `default_model_id` specifies which model loads on startup.

### App Settings (`config/app_config.yaml`)

Key configuration options:

- `default_language`: Starting language (`"fr"` or `"en"`)
- `default_display_time`: Seconds to show original text (default: 10)
- `min_words` / `max_words`: Wikipedia excerpt size range (60-120)
- `ollama.host` / `ollama.port`: Ollama server connection
- `summarization.target_sentences`: Target summary length (default: 2)
- `summarization.max_attempts`: Retry attempts for sentence validation (default: 2)

---

## Usage

### Main Workflow

1. **Select language** (FR/EN) in sidebar
2. **Choose LLM model** from available options
3. **Select mode**: Online (live Wikipedia) or Offline (local corpus)
4. **Adjust display time** (5-60 seconds)
5. **Click "Nouveau texte / New text"** to load a random excerpt
6. **Click "Démarrer / Start"** to begin the round
7. **Read the text** before it disappears
8. **Write your summary** from memory
9. **Submit** and see the AI's summary
10. **Compare** and reveal the original text

### Two-Pass Summarization

The app uses a clever "two-pass" strategy to ensure high-quality AI summaries:

1. **First pass (hidden)**: Extract key information from the full text
2. **Second pass (visible)**: Generate a polished N-sentence summary from the internal summary

This approach:
- Improves consistency with small models
- Reduces hallucinations
- Produces cleaner, more focused summaries
- Validates sentence count and retries if needed

---

## Offline Corpus

For reliable exhibition use without internet dependency, pre-generate a local corpus:

### Build Corpus

```bash
# French Wikipedia
python scripts/build_offline_corpus.py build --lang fr --n 300

# Simple English Wikipedia
python scripts/build_offline_corpus.py build --lang simple --n 300

# Append more entries
python scripts/build_offline_corpus.py build --lang fr --n 100 --append
```

### View Corpus Statistics

```bash
python scripts/build_offline_corpus.py stats
```

The corpus is saved in `data/wiki_corpus.jsonl` (JSONL format, one entry per line).

---

## Technical Details

### Architecture

- **Frontend**: Streamlit with custom CSS for dark theme
- **LLM Backend**: Ollama (local inference)
- **Data Source**: Wikipedia API (online) or local JSONL corpus (offline)
- **State Management**: Streamlit session state

### Models

Default: **Granite 3.1 MoE 3B**
- Multilingual (French/English)
- Fast on CPU/GPU
- Good balance of size vs. quality

Alternatives:
- **Llama 3**: Strong general-purpose performance
- **DeepSeek R1 14B**: Larger reasoning model (slower)
- **Mistral**: Compact and efficient

### File Structure

```
.
├── app.py                      # Main Streamlit application
├── CLAUDE.md                   # Project specification
├── README.md                   # This file
├── environment.yaml            # Conda environment
├── requirements.txt            # Python dependencies
├── config/
│   ├── models.json            # LLM model definitions
│   └── app_config.yaml        # App settings
├── data/
│   └── wiki_corpus.jsonl      # Offline corpus (generated)
├── scripts/
│   └── build_offline_corpus.py # Corpus builder
├── assets/
│   └── adservio-logo.svg      # Adservio branding
└── .streamlit/
    └── config.toml            # Streamlit theme
```

---

## Troubleshooting

### "Cannot connect to Ollama"

**Solution**: Ensure Ollama is running:

```bash
# Check if running
ollama list

# If not running, start it (varies by OS)
# On Linux:
ollama serve
```

### "Offline corpus not available"

**Solution**: Generate the corpus first:

```bash
python scripts/build_offline_corpus.py build --lang fr --n 300
```

### Models not found

**Solution**: Pull the required models:

```bash
ollama pull granite3.1-moe:3b
```

### Slow performance

**Solutions**:
- Use a smaller model (Granite 3B or Mistral)
- Reduce `max_words` in config (fewer words to process)
- Use offline mode (eliminates Wikipedia fetch time)
- Ensure Ollama is using GPU if available

---

## Exhibition Tips

1. **Use offline mode** for reliable performance without internet
2. **Pre-pull all models** before the event
3. **Test on exhibition hardware** to verify performance
4. **Keep display time** around 8-10 seconds (challenging but fair)
5. **Use Granite 3B model** for best speed/quality balance
6. **Have backup**: Keep multiple text lengths in corpus

---

## Credits

**Author**: Olivier Vitrac, PhD, HDR
**Email**: olivier.vitrac@adservio.fr
**Organization**: Adservio – Innovation Lab

**Technologies**:
- Streamlit (UI framework)
- Ollama (local LLM serving)
- Wikipedia API (content source)
- Granite / Llama / DeepSeek / Mistral (language models)

---

## License

© 2025 Adservio. All rights reserved.

*Adservio build sovereign, aligned, responsible and frugal AI.*
