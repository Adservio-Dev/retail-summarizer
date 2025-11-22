# GitHub Deployment Summary

## Repository Information

**Repository**: https://github.com/Adservio-Dev/retail-summarizer
**Organization**: Adservio-Dev
**Visibility**: Public
**License**: MIT License

## Release Information

**Version**: v0.3.2
**Release URL**: https://github.com/Adservio-Dev/retail-summarizer/releases/tag/v0.3.2
**Title**: v0.3.2 - Retail Exhibition Demo (Nov 24-25, 2025)
**Target Event**: Retail Exhibition, Porte de Versailles, Paris, France

## Author & Attribution

**Author**: Olivier Vitrac, PhD, HDR
**Copyright**: © 2025 Olivier Vitrac (Adservio)
**Email**: olivier.vitrac@adservio.fr
**Organization**: Adservio - Innovation Lab

## Commits Pushed

### Commit 1: Main Release
```
Release v0.3.2 - Retail Exhibition Demo (Nov 24-25, 2025)

Exhibition-ready version with all features for Adservio stand at Retail
exhibition, Porte de Versailles, Paris.

Features:
- Countdown circle timer at bottom right
- Fixed Démarrer button visibility
- Increased objective text size
- Animated game rules with Waooh effect
- Bilingual interface (FR/EN) with flags
- Version & author info in sidebar
- Two-pass AI summarization
- Online/offline modes with 600-entry corpus
- Dark theme optimized for exhibition

🤖 Generated with Claude Code (https://claude.com/claude-code)
```

### Commit 2: License
```
Add MIT License
```

## Files Included

### Core Application
- `app.py` - Main Streamlit application
- `config/models.json` - LLM model configurations
- `config/app_config.yaml` - Application settings
- `.streamlit/config.toml` - Dark theme configuration

### Documentation
- `README.md` - Comprehensive user guide
- `CLAUDE.md` - Project specification
- `RELEASE_NOTES.md` - Detailed release notes
- `CHANGELOG.md` - Version history
- `SYNOPSIS.md` - Project overview
- `RULES.md` - Game rules (FR/EN)
- `LICENSE` - MIT License
- `LAUNCH_INSTRUCTIONS.md` - Quick start guide
- `TEST_RESULTS.md` - Test report

### Environment & Scripts
- `environment.yaml` - Conda environment
- `requirements.txt` - Python dependencies
- `scripts/build_offline_corpus.py` - Corpus builder
- `run.sh` - Launch script
- `.gitignore` - Git ignore patterns

### Assets
- `assets/adservio-logo.svg` - Adservio branding
- `VERSION.txt` - Version file (0.3.2)

### Data (Git-ignored)
- `data/wiki_corpus.jsonl` - 600 Wikipedia excerpts (not in repo, generated locally)

## Key Features in v0.3.2

1. **Countdown Circle Timer**
   - Visual countdown at bottom right
   - SVG-based circular progress
   - Updates every 0.1 seconds

2. **Fixed UI Issues**
   - Démarrer button properly disappears after press
   - Increased objective text size for readability

3. **Complete Game Experience**
   - Animated rules with "Waooh" effect
   - Bilingual interface (🇫🇷 French / 🇬🇧 English)
   - Two-pass AI summarization
   - Online/offline modes
   - Dark theme optimized for exhibition

## Repository Configuration

- **Default Branch**: main
- **Authentication**: SSH (ovitrac account)
- **Remote**: origin → git@github.com:Adservio-Dev/retail-summarizer.git

## Next Steps for Exhibition

1. **Clone on exhibition machine**:
   ```bash
   git clone https://github.com/Adservio-Dev/retail-summarizer.git
   cd retail-summarizer
   ```

2. **Follow setup instructions in README.md**

3. **Test all features before exhibition**

4. **Use release v0.3.2 tag for stability**

## Deployment Date

**Pushed**: November 22, 2025
**Exhibition**: November 24-25, 2025
**Location**: Porte de Versailles, Paris, France

---

**Motto**: *Adservio builds sovereign, aligned, responsible and frugal AI.*
