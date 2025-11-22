# Release v0.3.2 - Retail Exhibition Demo

**Release Date**: November 22, 2025
**Exhibition**: Retail Exhibition Nov 24-25, 2025
**Location**: Porte de Versailles, Paris, France

## Overview

This release is production-ready for the Adservio stand at the Retail exhibition. The app demonstrates a fun, interactive "Human vs AI" summarization game using local, sovereign AI.

## Key Features

### Core Functionality
- **Bilingual Interface**: Full French 🇫🇷 and English 🇬🇧 support
- **Two-Pass Summarization**: Guaranteed high-quality AI summaries with sentence validation
- **Online/Offline Modes**: Works with live Wikipedia or pre-built corpus (600 entries included)
- **Local AI**: Powered by Ollama (Granite 3.1 MoE 3B default, with Mistral, DeepSeek alternatives)

### User Experience
- **Animated Game Rules**: Beautiful slide-up animation with "Waooh" effect
- **Countdown Circle Timer**: Visual countdown at bottom-right during reading phase
- **Sticky Header**: Adservio branding always visible
- **Dark Theme**: Optimized for exhibition stand displays
- **Responsive Design**: Wide layout for maximum visibility

### Exhibition-Ready
- **Fun & Engaging**: Game-like interface attracts visitors
- **Fast Performance**: Runs on local hardware, no cloud dependencies
- **Sovereign AI**: Demonstrates Adservio's approach to responsible, frugal AI
- **Professional Polish**: Smooth animations, clear UX, branded design

## Technical Stack

- **Framework**: Streamlit 1.51.0
- **AI Backend**: Ollama (local inference)
- **Models**: Granite 3.1 MoE 3B (default), Llama 3, Mistral, DeepSeek R1 14B
- **Data**: Wikipedia API + offline JSONL corpus (600 entries)
- **Language**: Python 3.11

## Installation

```bash
# 1. Create conda environment
conda env create -f environment.yaml

# 2. Activate environment
conda activate retail-summarizer

# 3. Build offline corpus (optional but recommended)
python scripts/build_offline_corpus.py build --lang fr --n 300
python scripts/build_offline_corpus.py build --lang simple --n 300

# 4. Ensure Ollama is running with required models
ollama pull granite3.1-moe:3b
ollama pull llama3:latest
ollama pull mistral:latest

# 5. Run the app
streamlit run app.py
# or use: ./run.sh
```

## Quick Start for Exhibition

1. **Pre-demo checklist**:
   - [ ] Ollama running on port 11434
   - [ ] Offline corpus built (600 entries)
   - [ ] Test both FR and EN modes
   - [ ] Verify countdown timer works
   - [ ] Check all animations display smoothly

2. **Recommended settings**:
   - Display time: 10 seconds (default)
   - Mode: Offline (for reliability)
   - Model: Granite 3.1 MoE 3B (best speed/quality)

3. **Troubleshooting**:
   - If Ollama connection fails, check `http://localhost:11434`
   - If corpus missing, run build script
   - Restart app if animations lag

## Version History

### v0.3.2 (Current - Exhibition Release)
- ✅ Countdown circle timer at bottom right
- ✅ Fixed "Démarrer" button visibility
- ✅ Increased objective text size for readability

### v0.3.1
- ✅ Fixed Markdown rendering in rules
- ✅ Fixed rules timing (show before button press)
- ✅ Added disappearing animation

### v0.3.0
- ✅ Game rules display with animations
- ✅ Language flags (🇫🇷 🇬🇧)
- ✅ Version & author info in sidebar
- ✅ Sticky header

### v0.2.0
- Two-pass summarization
- Bilingual support
- Online/offline modes

## Author

**Olivier Vitrac, PhD, HDR**
Head of Innovation Lab, Adservio
Email: olivier.vitrac@adservio.fr

## License

Proprietary - Adservio © 2025

## Exhibition Info

**Stand**: Adservio
**Event**: Retail Exhibition
**Dates**: November 24-25, 2025
**Venue**: Porte de Versailles, Paris, France

**Motto**: *Adservio builds sovereign, aligned, responsible and frugal AI.*
