#!/usr/bin/env python3
"""
Résumé Express – Humain vs IA
Streamlit app for retail exhibition stand at Adservio

Author: Olivier Vitrac, PhD, HDR
Email: olivier.vitrac@adservio.fr
"""

import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re

import requests
import streamlit as st
import wikipedia
import yaml


# ============================================================================
# Configuration Loading
# ============================================================================

@st.cache_resource
def load_config() -> dict:
    """Load application configuration from YAML."""
    config_path = Path("config/app_config.yaml")
    with open(config_path) as f:
        return yaml.safe_load(f)


@st.cache_resource
def load_models_config() -> dict:
    """Load LLM models configuration from JSON."""
    models_path = Path("config/models.json")
    with open(models_path) as f:
        return json.load(f)


@st.cache_data
def load_logo() -> str:
    """Load Adservio logo as embedded SVG data."""
    logo_path = Path("assets/adservio-logo.svg")
    return logo_path.read_text()


# ============================================================================
# Ollama Interface
# ============================================================================

def call_ollama(
    model_name: str,
    prompt: str,
    host: str,
    port: int,
    timeout_s: int = 60
) -> Optional[str]:
    """
    Call Ollama API to generate text.

    Args:
        model_name: Ollama model name (e.g., "granite3.1-moe:3b")
        prompt: The prompt to send
        host: Ollama host URL
        port: Ollama port
        timeout_s: Request timeout in seconds

    Returns:
        Generated text or None on error
    """
    url = f"{host}:{port}/api/generate"

    try:
        resp = requests.post(
            url,
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "").strip()

    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to Ollama at {host}:{port}. Please ensure Ollama is running.")
        return None
    except requests.exceptions.Timeout:
        st.error(f"Ollama request timed out after {timeout_s}s.")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"Ollama error: {e}")
        return None
    except Exception as e:
        st.error(f"Unexpected error calling Ollama: {e}")
        return None


def count_sentences(text: str) -> int:
    """Count sentences in text using simple heuristic."""
    # Split on period, exclamation, question mark followed by space or end
    sentences = re.split(r'[.!?]+(?:\s|$)', text.strip())
    # Filter out empty strings
    sentences = [s for s in sentences if s.strip()]
    return len(sentences)


def two_pass_summarization(
    wiki_chunk: str,
    model_name: str,
    lang: str,
    ollama_config: dict,
    target_sentences: int = 2,
    max_attempts: int = 2
) -> Tuple[Optional[str], Optional[str]]:
    """
    Perform two-pass summarization with sentence count validation.

    Pass 1: Extract key information (internal summary)
    Pass 2: Generate final N-sentence summary from internal summary

    Args:
        wiki_chunk: Original Wikipedia text
        model_name: Ollama model name
        lang: Language code ("fr" or "en")
        ollama_config: Ollama connection config
        target_sentences: Target number of sentences
        max_attempts: Maximum attempts for pass 2

    Returns:
        Tuple of (internal_summary, final_summary)
    """
    host = ollama_config["host"]
    port = ollama_config["port"]
    timeout = ollama_config["timeout_s"]

    # ========================================
    # PASS 1: Internal summary
    # ========================================
    if lang == "fr":
        prompt1 = f"""Tu es un assistant très compétent.
Ta tâche est d'analyser le texte suivant et d'en extraire les informations essentielles
de manière neutre et factuelle, en quelques points ou en une phrase structurée.

TEXTE:
\"\"\"{wiki_chunk}\"\"\"

Fournis un résumé interne concis qui capture les informations clés."""
    else:
        prompt1 = f"""You are a highly capable assistant.
Your task is to analyze the following text and extract the essential information
in a neutral and factual way, as a few key points or as one structured sentence.

TEXT:
\"\"\"{wiki_chunk}\"\"\"

Provide a concise internal summary that captures the key information."""

    internal_summary = call_ollama(model_name, prompt1, host, port, timeout)

    if internal_summary is None:
        return None, None

    # ========================================
    # PASS 2: Final summary with validation
    # ========================================
    best_summary = None
    best_distance = float('inf')

    for attempt in range(max_attempts):
        if lang == "fr":
            prompt2 = f"""Tu es un excellent assistant de vulgarisation.
À partir de ce résumé interne, rédige un résumé fluide et agréable en exactement {target_sentences} phrases,
dans un français clair, sans ajouter d'informations qui ne figurent pas dans le texte source.

RÉSUMÉ INTERNE:
\"\"\"{internal_summary}\"\"\"

RÉSUMÉ FINAL ({target_sentences} phrases):"""
        else:
            prompt2 = f"""You are an excellent explanatory assistant.
Using this internal summary, write a smooth and engaging summary in exactly {target_sentences} sentences,
in clear English, without adding information that is not present in the source.

INTERNAL SUMMARY:
\"\"\"{internal_summary}\"\"\"

FINAL SUMMARY ({target_sentences} sentences):"""

        final_summary = call_ollama(model_name, prompt2, host, port, timeout)

        if final_summary is None:
            continue

        # Count sentences
        n_sentences = count_sentences(final_summary)
        distance = abs(n_sentences - target_sentences)

        # Keep the closest one
        if distance < best_distance:
            best_distance = distance
            best_summary = final_summary

        # Perfect match, stop
        if distance == 0:
            break

    return internal_summary, best_summary


# ============================================================================
# Wikipedia Interface
# ============================================================================

def fetch_wikipedia_chunk(lang: str, min_words: int, max_words: int) -> Optional[Dict[str, str]]:
    """
    Fetch a random Wikipedia article and extract a chunk.

    Args:
        lang: Wikipedia language code ("fr" or "simple")
        min_words: Minimum chunk size
        max_words: Maximum chunk size

    Returns:
        Dict with "title" and "text" keys, or None on error
    """
    wikipedia.set_lang(lang)

    try:
        # Get random articles
        random_titles = wikipedia.random(pages=5)

        for title in random_titles:
            try:
                page = wikipedia.page(title, auto_suggest=False)
                content = page.content

                # Extract random chunk
                words = content.split()
                if len(words) < min_words:
                    continue

                chunk_size = random.randint(min_words, min(max_words, len(words)))
                max_start = len(words) - chunk_size

                if max_start < 0:
                    continue

                start_pos = random.randint(0, max_start)
                chunk_words = words[start_pos:start_pos + chunk_size]
                chunk_text = " ".join(chunk_words)

                return {
                    "title": page.title,
                    "text": chunk_text
                }

            except (wikipedia.exceptions.DisambiguationError,
                    wikipedia.exceptions.PageError):
                continue

        return None

    except Exception as e:
        st.error(f"Wikipedia fetch error: {e}")
        return None


def load_offline_corpus(corpus_path: Path, lang: str) -> List[dict]:
    """Load offline corpus entries for a specific language."""
    if not corpus_path.exists():
        return []

    entries = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                if entry.get("lang") == lang:
                    entries.append(entry)

    return entries


def get_offline_chunk(corpus_path: Path, lang: str) -> Optional[Dict[str, str]]:
    """Get a random chunk from offline corpus."""
    entries = load_offline_corpus(corpus_path, lang)

    if not entries:
        return None

    entry = random.choice(entries)
    return {
        "title": entry.get("title", "Unknown"),
        "text": entry.get("text", "")
    }


# ============================================================================
# UI Translations
# ============================================================================

TRANSLATIONS = {
    "fr": {
        "title": "🧠 Résumé Express – Humain vs IA",
        "tagline": "Adservio builds sovereign, aligned, responsible and frugal AI.",
        "language": "Langue",
        "model": "Modèle LLM",
        "mode": "Mode",
        "mode_online": "En ligne (Wikipedia live)",
        "mode_offline": "Hors ligne (corpus local)",
        "display_time": "Temps d'affichage (secondes)",
        "new_text": "📝 Nouveau texte",
        "start_round": "▶️ Démarrer",
        "times_up": "⏱️ Temps écoulé ! À vous de résumer le texte de mémoire.",
        "your_summary": "✍️ Votre résumé",
        "your_summary_placeholder": "Écrivez votre résumé ici...",
        "submit_summary": "✅ Valider mon résumé",
        "ai_thinking": "🤖 L'IA réfléchit...",
        "comparison_title": "📊 Comparaison",
        "human_col": "Votre résumé",
        "ai_col": "Résumé de l'IA",
        "show_original": "👁️ Afficher le texte original",
        "original_text_title": "📄 Texte original",
        "no_corpus": "⚠️ Le corpus hors ligne n'est pas disponible. Veuillez exécuter `python scripts/build_offline_corpus.py build --lang fr --n 300`",
        "fetch_error": "❌ Impossible de récupérer le texte. Veuillez réessayer.",
        "author": "Auteur",
    },
    "en": {
        "title": "🧠 Summary Express – Human vs AI",
        "tagline": "Adservio builds sovereign, aligned, responsible and frugal AI.",
        "language": "Language",
        "model": "LLM Model",
        "mode": "Mode",
        "mode_online": "Online (Wikipedia live)",
        "mode_offline": "Offline (local corpus)",
        "display_time": "Display time (seconds)",
        "new_text": "📝 New text",
        "start_round": "▶️ Start",
        "times_up": "⏱️ Time's up! Now write your summary from memory.",
        "your_summary": "✍️ Your summary",
        "your_summary_placeholder": "Write your summary here...",
        "submit_summary": "✅ Submit my summary",
        "ai_thinking": "🤖 AI is thinking...",
        "comparison_title": "📊 Comparison",
        "human_col": "Your summary",
        "ai_col": "AI summary",
        "show_original": "👁️ Show original text",
        "original_text_title": "📄 Original text",
        "no_corpus": "⚠️ Offline corpus not available. Please run `python scripts/build_offline_corpus.py build --lang simple --n 300`",
        "fetch_error": "❌ Failed to fetch text. Please try again.",
        "author": "Author",
    }
}


def t(key: str, lang: str) -> str:
    """Translate a key to the current language."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, key)


# ============================================================================
# Custom CSS
# ============================================================================

CUSTOM_CSS = """
<style>
body {
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.header-bar {
    position: sticky;
    top: 0;
    z-index: 999;
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 0.5rem 1rem;
    margin: -1rem -1rem 0 -1rem;
    background-color: #111827;
    border-bottom: 2px solid rgba(255, 152, 0, 0.3);
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3);
}

.header-logo {
    height: 48px;
}

.header-logo svg {
    height: 48px;
    width: auto;
}

.header-text {
    font-weight: 600;
    font-size: 1.425rem;
    color: #f9fafb;
    line-height: 1.3;
}

.main-content-spacer {
    height: 1rem;
}

.wikichunk {
    font-size: 1.6em;
    line-height: 1.5;
    padding: 1.5rem;
    background-color: rgba(255, 152, 0, 0.1);
    border-radius: 8px;
    border-left: 4px solid #ff9800;
    margin: 1rem 0;
}

.footer {
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.85rem;
    opacity: 0.8;
    text-align: center;
}

.footer a {
    color: #ff9800;
    text-decoration: none;
}

.footer a:hover {
    text-decoration: underline;
}
</style>
"""


# ============================================================================
# Session State Initialization
# ============================================================================

def init_session_state():
    """Initialize session state variables."""
    if "current_chunk" not in st.session_state:
        st.session_state.current_chunk = None
    if "current_title" not in st.session_state:
        st.session_state.current_title = None
    if "display_started_at" not in st.session_state:
        st.session_state.display_started_at = None
    if "display_duration" not in st.session_state:
        st.session_state.display_duration = None
    if "show_original_now" not in st.session_state:
        st.session_state.show_original_now = False
    if "ai_internal_summary" not in st.session_state:
        st.session_state.ai_internal_summary = None
    if "ai_summary" not in st.session_state:
        st.session_state.ai_summary = None
    if "human_summary" not in st.session_state:
        st.session_state.human_summary = ""
    if "round_started" not in st.session_state:
        st.session_state.round_started = False
    if "human_submitted" not in st.session_state:
        st.session_state.human_submitted = False


# ============================================================================
# Main Application
# ============================================================================

def main():
    """Main application entry point."""

    # Page config
    st.set_page_config(
        page_title="Résumé Express – Humain vs IA",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Load configs
    config = load_config()
    models_config = load_models_config()
    logo_data = load_logo()

    # Apply custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Initialize session state
    init_session_state()

    # ========================================
    # Persistent Header
    # ========================================
    st.markdown(
        f"""
        <div class="header-bar">
            <div class="header-logo">{logo_data}</div>
            <div class="header-text">
                Adservio builds sovereign, aligned, responsible and frugal AI.
            </div>
        </div>
        <div class="main-content-spacer"></div>
        """,
        unsafe_allow_html=True,
    )

    # ========================================
    # Sidebar Controls
    # ========================================
    with st.sidebar:
        # Language selection
        lang_options = {lang["id"]: lang["label"] for lang in config["supported_languages"]}
        current_lang = st.selectbox(
            t("language", config["default_language"]),
            options=list(lang_options.keys()),
            format_func=lambda x: lang_options[x],
            index=list(lang_options.keys()).index(config["default_language"])
        )

        # Title with current language
        st.title(t("title", current_lang))

        st.markdown("---")

        # Model selection
        models = models_config["models"]
        model_ids = [m["id"] for m in models]
        model_labels = {m["id"]: m["label"] for m in models}

        default_idx = model_ids.index(models_config["default_model_id"]) if models_config["default_model_id"] in model_ids else 0

        selected_model_id = st.selectbox(
            t("model", current_lang),
            options=model_ids,
            format_func=lambda x: model_labels[x],
            index=default_idx
        )

        selected_model = next(m for m in models if m["id"] == selected_model_id)

        with st.expander("ℹ️ Model info"):
            st.write(selected_model["description"])

        st.markdown("---")

        # Online/Offline mode
        mode_options = {
            "online": t("mode_online", current_lang),
            "offline": t("mode_offline", current_lang)
        }

        selected_mode = st.radio(
            t("mode", current_lang),
            options=list(mode_options.keys()),
            format_func=lambda x: mode_options[x]
        )

        st.markdown("---")

        # Display time slider
        display_time = st.slider(
            t("display_time", current_lang),
            min_value=config["min_display_time"],
            max_value=config["max_display_time"],
            value=config["default_display_time"]
        )

        st.markdown("---")

        # New text button
        if st.button(t("new_text", current_lang), use_container_width=True):
            # Reset state
            st.session_state.current_chunk = None
            st.session_state.current_title = None
            st.session_state.display_started_at = None
            st.session_state.display_duration = None
            st.session_state.show_original_now = False
            st.session_state.ai_internal_summary = None
            st.session_state.ai_summary = None
            st.session_state.human_summary = ""
            st.session_state.round_started = False
            st.session_state.human_submitted = False

            # Fetch new chunk
            wiki_lang = config["wikipedia_lang_online"][current_lang]

            with st.spinner("Loading..." if current_lang == "en" else "Chargement..."):
                if selected_mode == "online":
                    result = fetch_wikipedia_chunk(
                        wiki_lang,
                        config["min_words"],
                        config["max_words"]
                    )
                else:
                    corpus_path = Path(config["offline_corpus_path"])
                    result = get_offline_chunk(corpus_path, wiki_lang)

                if result:
                    st.session_state.current_chunk = result["text"]
                    st.session_state.current_title = result["title"]
                    st.session_state.display_duration = display_time
                else:
                    if selected_mode == "offline":
                        st.error(t("no_corpus", current_lang))
                    else:
                        st.error(t("fetch_error", current_lang))

            st.rerun()

    # ========================================
    # Main Content
    # ========================================

    # Check if we have a text loaded
    if st.session_state.current_chunk is None:
        st.info(t("new_text", current_lang) + " 👈")
        return

    # Display title if available
    if st.session_state.current_title:
        st.caption(f"**Wikipedia:** {st.session_state.current_title}")

    # ========================================
    # Round Flow
    # ========================================

    # Check if time expired
    if (st.session_state.show_original_now and
        st.session_state.display_started_at is not None and
        time.time() - st.session_state.display_started_at >= st.session_state.display_duration):
        st.session_state.show_original_now = False

    # Show original text or "time's up" message
    if st.session_state.show_original_now:
        st.markdown(
            f'<div class="wikichunk">{st.session_state.current_chunk}</div>',
            unsafe_allow_html=True
        )

        # Auto-refresh to hide text when time expires
        time.sleep(0.5)
        st.rerun()

    elif st.session_state.round_started:
        st.warning(t("times_up", current_lang))

    # Start button
    if not st.session_state.round_started:
        if st.button(t("start_round", current_lang), use_container_width=True, type="primary"):
            st.session_state.round_started = True
            st.session_state.show_original_now = True
            st.session_state.display_started_at = time.time()
            st.rerun()

        return

    # Human summary input
    st.markdown(f"### {t('your_summary', current_lang)}")

    human_summary_input = st.text_area(
        label="human_summary_label",
        value=st.session_state.human_summary,
        placeholder=t("your_summary_placeholder", current_lang),
        height=150,
        label_visibility="collapsed"
    )

    # Submit button
    if not st.session_state.human_submitted:
        if st.button(t("submit_summary", current_lang), use_container_width=True, type="primary"):
            st.session_state.human_summary = human_summary_input
            st.session_state.human_submitted = True
            st.rerun()

        return

    # Store the human summary
    st.session_state.human_summary = human_summary_input

    # ========================================
    # AI Summarization
    # ========================================

    if st.session_state.ai_summary is None:
        with st.spinner(t("ai_thinking", current_lang)):
            internal, final = two_pass_summarization(
                st.session_state.current_chunk,
                selected_model["ollama_name"],
                current_lang,
                config["ollama"],
                target_sentences=config["summarization"]["target_sentences"],
                max_attempts=config["summarization"]["max_attempts"]
            )

            st.session_state.ai_internal_summary = internal
            st.session_state.ai_summary = final

            st.rerun()

    # ========================================
    # Comparison Display
    # ========================================

    st.markdown(f"## {t('comparison_title', current_lang)}")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {t('human_col', current_lang)}")
        st.write(st.session_state.human_summary or "—")

    with col2:
        st.markdown(f"### {t('ai_col', current_lang)}")
        st.write(st.session_state.ai_summary or "—")

    # Show original text expander
    with st.expander(t("show_original", current_lang)):
        st.markdown(f"#### {t('original_text_title', current_lang)}")
        st.markdown(
            f'<div class="wikichunk">{st.session_state.current_chunk}</div>',
            unsafe_allow_html=True
        )

    # ========================================
    # Footer
    # ========================================
    st.markdown(
        f"""
        <div class="footer">
            <strong>{t("author", current_lang)}:</strong> Olivier Vitrac, PhD, HDR —
            <a href="mailto:olivier.vitrac@adservio.fr">olivier.vitrac@adservio.fr</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
