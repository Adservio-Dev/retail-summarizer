# Changelog

## Version 0.5.0 (2025-11-22)

### 🎯 Major Feature: Pedagogical "Cheat" Mode

This release focuses on usability improvements for live exhibition demos, allowing visitors to iteratively improve their summaries and learn from the AI.

#### New Features

1. **"Cheat" Button for Iterative Learning**
   - 🇫🇷 "🎯 Tricher (réviser mon résumé)" / 🇬🇧 "🎯 Cheat (revise my summary)"
   - Appears after initial submission and AI response
   - Allows users to edit their summary and recalculate semantic scores
   - AI summary remains unchanged (pedagogically correct)
   - Perfect for live demos where visitors want to experiment and "beat the machine"
   - Tooltip explains functionality in both languages
   - Only recalculates on demand (no keystroke-level computation)

2. **Single Correspondence Analysis Button**
   - Replaced two separate animation buttons with one unified button
   - 🇫🇷 "📊 Analyse des correspondances avec le texte original"
   - 🇬🇧 "📊 Correspondence analysis with original text"
   - Shows both Human and AI correspondence analyses together
   - Cleaner UI with toggle behavior

3. **Matrix Heatmap Visualization**
   - Replaced line-based animation with matrix heatmap
   - Shows ALL relationships (n_cand × n_ref) simultaneously
   - Three-column layout: Player Concepts | Similarity Matrix | Reference Concepts
   - Row labels (A, B, C...) and column labels (1, 2, 3...)
   - Color-coded cells: Green (>85%), Orange (70-85%), Gray (<70%)
   - Language-specific section titles
   - Reduced height (550px) for better page flow

4. **Smart Text Display with Ellipsis**
   - Automatically adds `...` at start if text begins with lowercase
   - Automatically adds `...` at end if text doesn't end with punctuation
   - Applied to both countdown display and expander view
   - Indicates that displayed text is an excerpt from longer article

5. **Enhanced Text Cleaning**
   - New `clean_wikipedia_text()` function in semantics_utils.py
   - Removes markdown headers (`=== Title ===` → `Title.`)
   - Cleans markdown links (`[text](url)` → `text`)
   - Removes bare URLs and Wikipedia metadata artifacts
   - Applied consistently across all display contexts

#### Critical Bug Fixes

1. **Unfair Semantic Scoring (CRITICAL)**
   - **Problem**: Both human and AI were compared to `ai_internal_summary`
   - **Result**: AI was comparing itself to itself (artificially inflated scores)
   - **Fix**: Changed default `reference_source: "raw"` in app_config.yaml
   - **Impact**: Both summaries now compared to original Wikipedia chunk (fair evaluation)

2. **Highlight Buttons Not Working**
   - Added `st.rerun()` after toggle state change
   - Buttons now respond immediately on first click

3. **Matrix Center Title**
   - Fixed hardcoded bilingual title to use language-specific translation
   - Now shows `t("similarity_matrix", lang)`

4. **F-string Variable Interpolation**
   - Fixed `{reference_concepts}` showing as literal text
   - Changed from regular `"""` strings to `f"""` strings

#### Configuration Changes

- `semantics.reference_source` default changed from `"internal"` to `"raw"`
- Ensures fair comparison: both human and AI evaluated against original Wikipedia text
- Comment added explaining pedagogical rationale

#### UI/UX Improvements

- Cheat button positioned in 2-column layout (75% space / 25% button)
- All highlight/correspondence buttons now include `st.rerun()` for immediate feedback
- Matrix iframe height optimized (800px → 550px)
- Cleaner separation between sections
- Better tooltip integration

#### Performance Notes

- Cheat mode only recalculates on button click (no keystroke overhead)
- Resets semantic visualization states to force fresh rendering
- Maintains AI summary in session state (no re-generation needed)

#### Pedagogical Benefits

- Visitors can experiment with different phrasings in real-time
- Learn how word choice affects semantic similarity scores
- Iteratively improve summaries to "beat the machine"
- Perfect for exhibition booth engagement
- Encourages active learning through trial and error

## Version 0.4.0 (2025-11-22)

### 🚀 Major Feature: Semantic Analysis

This release adds comprehensive semantic comparison capabilities using multilingual embeddings.

#### New Features

1. **Semantic Concept Highlighting**
   - Two toggle buttons: "Highlight concepts (You vs Text)" and "Highlight concepts (AI vs Text)"
   - Visual highlighting (orange background) for semantically matching content
   - Sentence-level similarity detection with configurable threshold (default 0.7)
   - Works in both French and English

2. **Comprehensive Semantic Scoreboard**
   - Side-by-side comparison table with 6 metrics:
     - Final score (/100): Composite metric with length penalty
     - Global similarity (%): Overall semantic closeness
     - Concept coverage (0–1): Fraction of reference concepts captured
     - Semantic focus (0–1): Relevance of candidate content
     - Length penalty (0–1): Gaussian penalty around target word count
     - Word count: Number of tokens in summary
   - Winner determination with visual feedback (success/info/warning)
   - Configurable weights for composite scoring (α=0.4, β=0.3, γ=0.3)

3. **Smart Reference Selection**
   - Uses `ai_internal_summary` by default (denoised factual baseline)
   - Configurable via `semantics.reference_source` in app_config.yaml
   - Can switch to raw `current_chunk` if needed

4. **Animated Concept Flow Visualization**
   - Beautiful animated visualization showing Player→Reference concept mapping
   - Separate animations for "Human vs Original Text" and "AI vs Original Text"
   - Sequential reveal with staggered fade-in animations
   - Flowing curved lines connecting matched concepts
   - Color-coded connection strength:
     - Green (strong): similarity >85%
     - Orange (medium): similarity 70-85%
     - Gray (weak): similarity <70%
   - Shows extracted content words (nouns, verbs, proper names) from player sentences
   - Responsive grid layout with three columns: Player | Connections | Reference
   - Smooth SVG path animations with bezier curves
   - Integrated with highlight toggle buttons

#### Technical Implementation

1. **New Module: `semantics_utils.py` (633 lines)**
   - Sentence embedding model: `paraphrase-multilingual-MiniLM-L12-v2`
   - Singleton pattern for model caching
   - Functions for:
     - Embedding generation and similarity computation
     - Coverage and focus scoring
     - Length penalty calculation
     - HTML highlighting generation with stopword filtering
     - Detailed concept matching analysis for animations
   - Stopword filtering: 70+ common FR/EN function words excluded
   - Content word extraction: filters articles, pronouns, short tokens (<2 chars)
   - Empty text handling: returns all-zero metrics for empty summaries

2. **Pre-install Script**
   - `scripts/preinstall_semantics_model.py` for offline model caching
   - Eliminates first-run latency
   - Validates model functionality

3. **Configuration Updates**
   - New `semantics` section in `app_config.yaml`:
     - `reference_source`: "internal" or "raw"
     - `similarity_threshold`: 0.7
     - `target_word_count`: 50
     - `weights`: {alpha: 0.4, beta: 0.3, gamma: 0.3}

4. **Dependencies Added**
   - sentence-transformers>=3.0.0
   - torch>=2.1.0
   - numpy>=1.26.0
   - scikit-learn>=1.4.0
   - pandas>=2.0.0,<2.2.0

#### UI Enhancements

- Bilingual translations for all semantic features (FR/EN)
- Session state management for highlight toggles
- Responsive two-column layout for comparisons
- HTML-based semantic scoreboard with proper `<strong>` tags
- Final score displayed in large (1.4rem), bold, orange text
- Animated concept flow with CSS keyframe animations
- SVG path drawing with stroke-dasharray technique
- Staggered animation delays (0.15s per element)
- Clear visual hierarchy with separators
- Animation buttons integrated with highlight toggles

#### Bug Fixes

1. **Empty Summary Scoring** (Critical)
   - Empty human summaries now correctly score 0.0 across all metrics
   - Early return prevents unnecessary embedding computation

2. **Stopword Highlighting** (Critical)
   - Articles, pronouns, and function words no longer highlighted
   - Only content words (nouns, verbs, proper names ≥2 chars) highlighted
   - 70+ stopwords filtered for FR/EN

3. **Score Formatting** (Critical)
   - Replaced markdown `**bold**` with HTML `<strong>` tags
   - Pure HTML table builder ensures proper rendering in Streamlit
   - First row styled with font-size:1.4rem and color:#ff9800

#### Performance Notes

- Model loads once per process (cached with `@lru_cache`)
- Embeddings computed on-demand
- Efficient numpy operations for similarity calculations
- Target: <1s for semantic analysis on typical summaries

#### Configuration Example

```yaml
semantics:
  reference_source: "internal"  # Use ai_internal_summary
  similarity_threshold: 0.7
  target_word_count: 50
  weights:
    alpha: 0.4  # Global similarity
    beta: 0.3   # Coverage
    gamma: 0.3  # Focus
```

## Version 0.3.2 (2025-11-22)

### New Features

1. **Countdown Circle Timer**
   - Beautiful animated countdown circle at bottom right of page
   - Shows remaining time in seconds
   - Circular progress indicator fills/empties as time passes
   - Orange accent color matching app theme
   - Fixed position, always visible during countdown
   - Updates smoothly every 0.1 seconds

### Bug Fixes

- Fixed "Démarrer" button visibility - button now properly disappears after being pressed
- Button logic corrected: only shows when `not round_started`

### Technical Changes

- Added countdown SVG circle with stroke-dasharray animation
- Reduced sleep time to 0.1s for smoother countdown updates
- Added CSS classes: `.countdown-circle`, `.countdown-svg`, `.countdown-circle-progress`
- Improved timing precision with real-time calculations

## Version 0.3.1 (2025-11-22)

### Bug Fixes

- Fixed Markdown rendering in game rules (converted to HTML)
- Fixed rules timing - now appear BEFORE "Démarrer" button, not after timeout
- Added disappearing animation when rules vanish

### Technical Changes

- Converted `GAME_RULES` from Markdown to HTML
- Added `fadeOutDown` CSS animation
- Improved session state management

## Version 0.3 (2025-11-22)

### New Features

1. **Language Selection with Emoji Flags**
   - Language selector now displays 🇫🇷 for French and 🇬🇧 for English
   - More visual and intuitive language switching

2. **Game Rules Display**
   - Rules extracted from RULES.md and integrated into the app
   - Rules shown at startup (below "Nouveau texte" button)
   - Rules shown between questions with animated "Waooh" effect
   - Beautiful gradient box with orange accent colors

3. **Animated Rules with "Waooh" Effect**
   - Custom CSS animation `slideUpWaooh`
   - Rules slide up from bottom of page with bounce effect
   - 1.2s animation with cubic-bezier easing for smooth motion
   - Scale and opacity transitions for dramatic entrance

4. **Version and Author Information**
   - Version dynamically loaded from VERSION.txt
   - Author info (Olivier Vitrac, PhD, HDR) displayed at bottom of sidebar
   - Email link with orange accent color
   - Always visible for professional presentation

### Improvements

- Header text increased by 50% (tagline now 1.425rem)
- Logo size increased by 20% (now 48px)
- Fixed typo: "Adservio build" → "Adservio builds"
- Sticky header that stays at top while scrolling
- Better visual hierarchy with spacing improvements

### Technical Changes

- Added `load_version()` function to read VERSION.txt
- Added `GAME_RULES` dictionary with bilingual content
- Enhanced CSS with animation keyframes
- Improved session state management

## Version 0.2 (2025-11-21)

- Initial working version with all core features
- Bilingual support (FR/EN)
- Two-pass summarization
- Online/offline modes
- Ollama integration

## Version 0.1 (2025-11-20)

- Initial prototype
- Basic functionality
