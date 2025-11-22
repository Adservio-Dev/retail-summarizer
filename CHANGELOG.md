# Changelog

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
