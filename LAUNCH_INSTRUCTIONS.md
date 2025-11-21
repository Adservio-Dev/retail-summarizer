# Launch Instructions - Retail Summarizer Exhibition

## Quick Start

### 1. Activate Environment
```bash
conda activate retail-summarizer
```

### 2. Verify Ollama is Running
```bash
# Check Ollama status
ollama list

# If not running, start it
ollama serve
```

### 3. Launch Application
```bash
streamlit run app.py
```

The app will automatically open in your browser at: **http://localhost:8501**

---

## Pre-Exhibition Checklist

### Before the Event
- [ ] Test internet connection (for online mode backup)
- [ ] Verify Ollama is running: `ollama list`
- [ ] Confirm all models are available:
  - `granite3.1-moe:3b` (default)
  - `llama3:latest`
  - `deepseek-r1:14b`
  - `mistral:latest`
- [ ] Test the app: `streamlit run app.py`
- [ ] Verify offline corpus: `python scripts/build_offline_corpus.py stats`

### Recommended Exhibition Settings
- **Language**: Start with French (Français)
- **Mode**: Offline (for reliability - no internet needed)
- **Model**: Granite 3.1 MoE 3B (fastest, best quality/speed balance)
- **Display Time**: 8-10 seconds (challenging but fair)

---

## During the Exhibition

### For Visitors
1. Select language (Français/English)
2. Click "Nouveau texte / New text" to load a Wikipedia excerpt
3. Click "Démarrer / Start" to begin the round
4. Read the text before it disappears (default: 10 seconds)
5. Write your summary from memory
6. Click "Valider mon résumé / Submit my summary"
7. See the AI's summary and compare!
8. Click "Afficher le texte original / Show original text" to reveal

### Tips for Demonstrations
- Start with **Offline mode** - it's faster and doesn't require internet
- Use **French language** for Paris audience
- **Granite 3.1 MoE 3B** is the best default model
- The app remembers settings between rounds
- You can change models mid-game to show different AI capabilities

### Troubleshooting During Demo

**If app is slow:**
- Switch to Offline mode
- Use Granite 3.1 MoE (fastest model)

**If Ollama errors occur:**
- Check: `ollama list` (verify models are loaded)
- Restart Ollama: `ollama serve`

**If corpus is missing:**
- Run: `python scripts/build_offline_corpus.py stats`
- Rebuild if needed: `python scripts/build_offline_corpus.py build --lang fr --n 300`

---

## Technical Details

### System Requirements
- **OS**: Linux (Ubuntu/Debian), macOS, or Windows
- **RAM**: 8GB minimum (16GB recommended for larger models)
- **Disk**: ~15GB for models + corpus
- **Python**: 3.11 via Conda
- **Network**: Optional (only for online mode)

### File Locations
- **App**: `app.py`
- **Config**: `config/app_config.yaml`, `config/models.json`
- **Corpus**: `data/wiki_corpus.jsonl` (600 entries)
- **Logs**: Streamlit logs shown in terminal

### Corpus Statistics
- **Total entries**: 600
- **French**: 300 entries
- **English**: 300 entries
- **Word range**: 60-120 words per entry
- **Average**: 88.4 words

---

## After the Exhibition

### Cleanup (Optional)
```bash
# Stop Streamlit (Ctrl+C in terminal)
# Deactivate environment
conda deactivate
```

### Rebuild Corpus (if needed)
```bash
# French
python scripts/build_offline_corpus.py build --lang fr --n 300

# English
python scripts/build_offline_corpus.py build --lang simple --n 300 --append

# Check stats
python scripts/build_offline_corpus.py stats
```

---

## Contact

**Author**: Olivier Vitrac, PhD, HDR  
**Email**: olivier.vitrac@adservio.fr  
**Organization**: Adservio - Innovation Lab

**Adservio build sovereign, aligned, responsible and frugal AI.**

---

**Ready for Paris Retail Expo at Porte de Versailles!** 🚀
