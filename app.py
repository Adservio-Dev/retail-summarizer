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
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re

import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
import wikipedia
import yaml

import semantics_utils as su

# Suppress BeautifulSoup parser warning from wikipedia library
warnings.filterwarnings("ignore", category=UserWarning, module="wikipedia")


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


@st.cache_data
def load_version() -> str:
    """Load version from VERSION.txt."""
    version_path = Path("VERSION.txt")
    if version_path.exists():
        return version_path.read_text().strip()
    return "0.0"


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

def add_display_ellipsis(text: str) -> str:
    """
    Add ellipsis to chunk text for display if it appears to be truncated.

    Rules:
    - Add "..." at start if doesn't start with uppercase letter
    - Add "..." at end if doesn't end with sentence-ending punctuation

    Args:
        text: Raw chunk text

    Returns:
        Text with ellipsis added where appropriate
    """
    if not text:
        return text

    text = text.strip()

    # Check if we need leading ellipsis
    needs_leading = (
        len(text) > 0 and
        not text[0].isupper() and
        not text.startswith('...') and
        not text.startswith('…')
    )

    # Check if we need trailing ellipsis
    needs_trailing = (
        len(text) > 0 and
        not text.endswith('.') and
        not text.endswith('!') and
        not text.endswith('?') and
        not text.endswith('...') and
        not text.endswith('…')
    )

    if needs_leading:
        text = '...' + text
    if needs_trailing:
        text = text + '...'

    return text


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

GAME_RULES = {
    "fr": """
<h3>🎮 Objectif</h3>
<p>Lire un texte réel pendant quelques secondes… puis le résumer <strong>de mémoire</strong> et le comparer avec le résumé produit par notre <strong>IA souveraine Adservio</strong>.</p>

<h3>🕹️ Comment jouer ?</h3>
<ol>
<li><strong>Choisissez la langue</strong> du jeu (Français ou Anglais).</li>
<li>Appuyez sur <strong>"Nouveau texte"</strong> : un extrait réel de Wikipedia apparaît.</li>
<li>Vous avez <strong>quelques secondes</strong> pour le lire (le temps est indiqué).</li>
<li>Le texte disparaît : ✍️ <strong>Rédigez votre résumé</strong> dans la zone prévue.</li>
<li>Pendant ce temps, l'IA génère un <strong>résumé en deux passes</strong> pour garantir cohérence et précision.</li>
<li>Comparez votre résumé à celui de l'IA.</li>
<li>Cliquez sur <strong>"Afficher le texte original"</strong> pour vérifier ce que vous aviez retenu !</li>
</ol>

<h3>🌚 Particularités du jeu</h3>
<ul>
<li>Fonctionne <strong>en temps réel</strong>, même hors ligne.</li>
<li>IA locale, <strong>souveraine et frugale</strong>, fournie par Adservio.</li>
<li>Textes authentiques, variés et surprenants.</li>
<li>Une expérience fun, rapide et accessible à tous !</li>
</ul>
""",
    "en": """
<h3>🎮 Objective</h3>
<p>Read a real text for a few seconds… then summarize it <strong>from memory</strong> and compare your result to the summary produced by our <strong>Adservio sovereign AI</strong>.</p>

<h3>🕹️ How to play</h3>
<ol>
<li><strong>Choose the language</strong> (French or English).</li>
<li>Press <strong>"New text"</strong>: a real Wikipedia excerpt appears.</li>
<li>You have <strong>a few seconds</strong> to read it (timer shown on screen).</li>
<li>The text disappears: ✍️ <strong>Write your summary</strong> in the input box.</li>
<li>Meanwhile, the AI generates a <strong>two-pass summary</strong> for maximum clarity.</li>
<li>Compare your summary with the AI's summary.</li>
<li>Click <strong>"Show original text"</strong> to reveal what the text actually said!</li>
</ol>

<h3>🌚 Game Highlights</h3>
<ul>
<li>Runs in <strong>real-time</strong>, even offline.</li>
<li><strong>Local, sovereign, frugal AI</strong> powered by Adservio.</li>
<li>Real, diverse, and surprising Wikipedia content.</li>
<li>Quick, fun, and accessible to everyone!</li>
</ul>
"""
}

TRANSLATIONS = {
    "fr": {
        "title": "🧠 Résumé Express – Humain vs IA",
        "tagline": "Adservio builds sovereign, aligned, responsible and frugal AI.",
        "language": "🌐 Langue",
        "flag": "🇫🇷",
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
        "version": "Version",
        "game_rules_title": "🇫🇷 Règles du jeu — Résumé Express : Humain vs IA",
        "highlight_human": "🔍 Surligner les concepts (Vous vs Texte)",
        "highlight_ai": "🔍 Surligner les concepts (IA vs Texte)",
        "cheat_button": "🎯 Tricher (réviser mon résumé)",
        "cheat_tooltip": "Modifiez votre résumé ci-dessus et cliquez ici pour recalculer l'analyse. L'IA ne change pas, mais vos scores seront mis à jour.",
        "semantic_scoreboard": "🏆 Tableau Sémantique",
        "semantic_scoreboard_tooltip": "Évaluation sémantique multi-dimensionnelle comparant votre résumé et celui de l'IA au texte original",
        "final_score": "Score final (/100)",
        "final_score_tooltip": "Score composite combinant similarité, couverture, focus et longueur. Formule : S = 100 × [α·sim + β·couv + γ·focus] × pénalité (α=0.4, β=0.3, γ=0.3)",
        "global_similarity": "Similarité globale (%)",
        "global_similarity_tooltip": "Similarité cosinus entre les embeddings moyens du résumé et du texte original. Mesure la proximité sémantique globale dans l'espace vectoriel (384 dimensions)",
        "concept_coverage": "Couverture des concepts (0–1)",
        "concept_coverage_tooltip": "Fraction des phrases du texte original capturées par le résumé (similarité ≥65%). Formule : couv = (nb phrases captées) / (nb phrases référence)",
        "semantic_focus": "Focus sémantique (0–1)",
        "semantic_focus_tooltip": "Fraction du contenu du résumé aligné avec le texte original (similarité ≥65%). Mesure la pertinence : évite le hors-sujet. Formule : focus = (nb phrases alignées) / (nb phrases résumé)",
        "length_penalty": "Pénalité de longueur (0–1)",
        "length_penalty_tooltip": "Pénalité gaussienne pour résumés trop courts ou trop longs. Optimum : 50 mots. Formule : p = exp(-((n-50)/25)²) où n = nombre de mots",
        "word_count": "Nombre de mots",
        "word_count_tooltip": "Nombre total de mots dans le résumé (tokens alphanumériques uniquement)",
        "you_col": "Vous",
        "ai_col_short": "IA",
        "metric_col": "Métrique",
        "human_wins": "🎉 Votre résumé est plus proche du texte d'origine que celui de l'IA !",
        "ai_wins": "🤖 L'IA fait légèrement mieux sur ce texte. À vous de prendre votre revanche !",
        "tie": "⚖️ Match nul : vos deux résumés sont très proches sémantiquement.",
        "correspondence_analysis": "📊 Analyse des correspondances avec le texte original",
        "human_correspondence_title": "Résumé Humain vs Texte Original",
        "ai_correspondence_title": "Résumé IA vs Texte Original",
        "player_concepts": "Concepts du Joueur",
        "player_concepts_tooltip": "Phrases-clés extraites du résumé (Humain ou IA). Chaque ligne représente un concept à comparer avec le texte original",
        "reference_concepts": "Concepts de Référence",
        "reference_concepts_tooltip": "Phrases-clés extraites du texte original Wikipedia. Chaque colonne représente un concept du texte source",
        "similarity_matrix": "Matrice de Similarité",
        "similarity_matrix_tooltip": "Matrice (n×m) montrant la similarité cosinus entre chaque phrase du résumé (lignes A,B,C...) et chaque phrase du texte original (colonnes 1,2,3...). Valeurs : 0-100%",
        "match_strength": "Force de correspondance :",
        "strong_match": "Fort (>85%)",
        "medium_match": "Moyen (70-85%)",
        "weak_match": "Faible (<70%)",
    },
    "en": {
        "title": "🧠 Summary Express – Human vs AI",
        "tagline": "Adservio builds sovereign, aligned, responsible and frugal AI.",
        "language": "🌐 Language",
        "flag": "🇬🇧",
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
        "version": "Version",
        "game_rules_title": "🇬🇧 Game Rules — Summary Express: Human vs AI",
        "highlight_human": "🔍 Highlight concepts (You vs Text)",
        "highlight_ai": "🔍 Highlight concepts (AI vs Text)",
        "cheat_button": "🎯 Cheat (revise my summary)",
        "cheat_tooltip": "Modify your summary above and click here to recalculate the analysis. The AI doesn't change, but your scores will be updated.",
        "semantic_scoreboard": "🏆 Semantic Scoreboard",
        "semantic_scoreboard_tooltip": "Multi-dimensional semantic evaluation comparing your summary and the AI's against the original text",
        "final_score": "Final score (/100)",
        "final_score_tooltip": "Composite score combining similarity, coverage, focus and length. Formula: S = 100 × [α·sim + β·cov + γ·focus] × penalty (α=0.4, β=0.3, γ=0.3)",
        "global_similarity": "Global similarity (%)",
        "global_similarity_tooltip": "Cosine similarity between mean embeddings of summary and original text. Measures overall semantic proximity in vector space (384 dimensions)",
        "concept_coverage": "Concept coverage (0–1)",
        "concept_coverage_tooltip": "Fraction of original text phrases captured by the summary (similarity ≥65%). Formula: cov = (captured phrases) / (reference phrases)",
        "semantic_focus": "Semantic focus (0–1)",
        "semantic_focus_tooltip": "Fraction of summary content aligned with original text (similarity ≥65%). Measures relevance: avoids off-topic content. Formula: focus = (aligned phrases) / (summary phrases)",
        "length_penalty": "Length penalty (0–1)",
        "length_penalty_tooltip": "Gaussian penalty for summaries too short or too long. Optimum: 50 words. Formula: p = exp(-((n-50)/25)²) where n = word count",
        "word_count": "Word count",
        "word_count_tooltip": "Total number of words in the summary (alphanumeric tokens only)",
        "you_col": "You",
        "ai_col_short": "AI",
        "metric_col": "Metric",
        "human_wins": "🎉 Your summary is closer to the original text than the AI's!",
        "ai_wins": "🤖 The AI does slightly better on this text. Time for your revenge!",
        "tie": "⚖️ It's a tie: both summaries are semantically very close.",
        "correspondence_analysis": "📊 Correspondence analysis with original text",
        "human_correspondence_title": "Human Summary vs Original Text",
        "ai_correspondence_title": "AI Summary vs Original Text",
        "player_concepts": "Player Concepts",
        "player_concepts_tooltip": "Key phrases extracted from the summary (Human or AI). Each row represents a concept to compare with the original text",
        "reference_concepts": "Reference Concepts",
        "reference_concepts_tooltip": "Key phrases extracted from the original Wikipedia text. Each column represents a concept from the source text",
        "similarity_matrix": "Similarity Matrix",
        "similarity_matrix_tooltip": "Matrix (n×m) showing cosine similarity between each summary phrase (rows A,B,C...) and each original text phrase (columns 1,2,3...). Values: 0-100%",
        "match_strength": "Match strength:",
        "strong_match": "Strong (>85%)",
        "medium_match": "Medium (70-85%)",
        "weak_match": "Weak (<70%)",
    }
}


def t(key: str, lang: str) -> str:
    """Translate a key to the current language."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, key)


def build_score_table_html(metrics_h: dict, metrics_ai: dict, lang: str) -> str:
    """
    Build semantic score comparison table as HTML with proper styling.

    Args:
        metrics_h: Metrics for human summary
        metrics_ai: Metrics for AI summary
        lang: Current language code

    Returns:
        str: HTML table with styled scores
    """
    rows_data = [
        (t("final_score", lang),
         t("final_score_tooltip", lang),
         f"{metrics_h['final_score']:.1f}",
         f"{metrics_ai['final_score']:.1f}",
         True),  # First row is special (bold, large)
        (t("global_similarity", lang),
         t("global_similarity_tooltip", lang),
         f"{metrics_h['global_similarity_pct']:.1f}",
         f"{metrics_ai['global_similarity_pct']:.1f}",
         False),
        (t("concept_coverage", lang),
         t("concept_coverage_tooltip", lang),
         f"{metrics_h['coverage']:.2f}",
         f"{metrics_ai['coverage']:.2f}",
         False),
        (t("semantic_focus", lang),
         t("semantic_focus_tooltip", lang),
         f"{metrics_h['focus']:.2f}",
         f"{metrics_ai['focus']:.2f}",
         False),
        (t("length_penalty", lang),
         t("length_penalty_tooltip", lang),
         f"{metrics_h['length_penalty']:.2f}",
         f"{metrics_ai['length_penalty']:.2f}",
         False),
        (t("word_count", lang),
         t("word_count_tooltip", lang),
         f"{metrics_h['word_count']}",
         f"{metrics_ai['word_count']}",
         False),
    ]

    html = """
    <table class="score-table" style="width:100%; border-collapse: collapse; margin: 1rem 0;">
        <thead>
            <tr style="border-bottom: 2px solid rgba(255, 152, 0, 0.4);">
                <th style="text-align:left; padding:0.5rem; font-weight:600;">{metric_col}</th>
                <th style="text-align:center; padding:0.5rem; font-weight:600;">{you_col}</th>
                <th style="text-align:center; padding:0.5rem; font-weight:600;">{ai_col}</th>
            </tr>
        </thead>
        <tbody>
    """.format(
        metric_col=t("metric_col", lang),
        you_col=t("you_col", lang),
        ai_col=t("ai_col_short", lang)
    )

    for metric, tooltip, val_h, val_ai, is_final in rows_data:
        if is_final:
            # Final score row: bold, larger, orange, with tooltip
            html += (
                '<tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">'
                f'<td style="padding:0.8rem;" title="{tooltip}"><strong>{metric}</strong> ℹ️</td>'
                '<td style="text-align:center; padding:0.8rem;">'
                f'<strong style="font-size:1.4rem; color:#ff9800;">{val_h}</strong>'
                '</td>'
                '<td style="text-align:center; padding:0.8rem;">'
                f'<strong style="font-size:1.4rem; color:#ff9800;">{val_ai}</strong>'
                '</td>'
                '</tr>'
            )
        else:
            html += (
                '<tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.1);">'
                f'<td style="padding:0.5rem; cursor:help;" title="{tooltip}">{metric} ℹ️</td>'
                f'<td style="text-align:center; padding:0.5rem;">{val_h}</td>'
                f'<td style="text-align:center; padding:0.5rem;">{val_ai}</td>'
                '</tr>'
            )

    html += """
        </tbody>
    </table>
    """

    return html


def build_concept_animation_html(
    player_text: str,
    ref_text: str,
    player_name: str,
    lang: str,
    threshold: float = 0.7
) -> str:
    """
    Build matrix heatmap visualization showing Player vs Reference concept similarities.
    Displays ALL relationships (one-to-many) using a colored grid.

    Args:
        player_text: Player's summary (human or AI)
        ref_text: Reference text chunk
        player_name: "human" or "ai" (for styling)
        lang: Language code ("fr" or "en")
        threshold: Similarity threshold for color coding

    Returns:
        HTML string with matrix heatmap visualization
    """
    # Get similarity matrix
    analysis = su.compute_phrase_similarity_matrix(ref_text, player_text)

    if not analysis["cand_phrases"] or not analysis["ref_phrases"]:
        return "<p style='opacity:0.6;'>No concepts to visualize.</p>"

    # Get data
    cand_phrases = analysis["cand_phrases"]
    ref_phrases = analysis["ref_phrases"]
    sim_matrix = analysis["similarity_matrix"]  # Shape: (n_cand, n_ref)
    n_cand = analysis["n_cand"]
    n_ref = analysis["n_ref"]

    # Get translations
    match_strength = t("match_strength", lang)
    strong_match = t("strong_match", lang)
    medium_match = t("medium_match", lang)
    weak_match = t("weak_match", lang)
    player_concepts = t("player_concepts", lang)
    player_concepts_tooltip = t("player_concepts_tooltip", lang)
    reference_concepts = t("reference_concepts", lang)
    reference_concepts_tooltip = t("reference_concepts_tooltip", lang)
    similarity_matrix_title = t("similarity_matrix", lang)
    similarity_matrix_tooltip = t("similarity_matrix_tooltip", lang)

    # Generate row labels (A, B, C...)
    row_labels = [chr(65 + i) for i in range(n_cand)]  # A, B, C, D...

    # Generate column labels (1, 2, 3...)
    col_labels = [str(i + 1) for i in range(n_ref)]  # 1, 2, 3, 4...

    # Build complete HTML with inline styles (for components.html iframe)
    # Use double braces {{ }} to escape literal braces in f-string
    html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
body {{
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background-color: #0e1117;
    color: #f9fafb;
    margin: 0;
    padding: 1rem;
}}
.matrix-container {{
    background: linear-gradient(135deg, rgba(255, 152, 0, 0.05), rgba(255, 152, 0, 0.02));
    border: 1px solid rgba(255, 152, 0, 0.2);
    border-radius: 12px;
    padding: 1.5rem;
}}
.legend {{
    display: flex;
    gap: 1.5rem;
    margin-bottom: 1.5rem;
    font-size: 0.85rem;
    justify-content: center;
    flex-wrap: wrap;
}}
.legend-item {{
    display: flex;
    align-items: center;
    gap: 0.4rem;
}}
.legend-color {{
    width: 20px;
    height: 3px;
    border-radius: 2px;
}}
.matrix-layout {{
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 1rem;
    align-items: start;
}}
.player-list {{
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
}}
.ref-list {{
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
}}
.phrase-item {{
    background: rgba(31, 41, 51, 0.7);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 6px;
    padding: 0.6rem 0.8rem;
    font-size: 0.85rem;
    line-height: 1.4;
    opacity: 0;
    animation: fadeIn 0.4s ease forwards;
}}
.phrase-item.player {{
    border-left: 3px solid #ff9800;
}}
.phrase-item.reference {{
    border-right: 3px solid #4CAF50;
}}
.phrase-label {{
    display: inline-block;
    background: #ff9800;
    color: #111;
    padding: 0.2rem 0.5rem;
    border-radius: 4px;
    font-weight: 700;
    font-size: 0.75rem;
    margin-right: 0.5rem;
}}
.phrase-label.ref {{
    background: #4CAF50;
}}
.heatmap {{
    display: grid;
    gap: 2px;
    padding: 0.5rem;
}}
.heatmap-cell {{
    aspect-ratio: 1;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.7rem;
    font-weight: 600;
    cursor: pointer;
    opacity: 0;
    animation: fadeIn 0.3s ease forwards;
    transition: transform 0.2s ease;
}}
.heatmap-cell:hover {{
    transform: scale(1.1);
    z-index: 10;
}}
.heatmap-cell.strong {{
    background-color: #4CAF50;
    color: #fff;
}}
.heatmap-cell.medium {{
    background-color: #ff9800;
    color: #111;
}}
.heatmap-cell.weak {{
    background-color: rgba(255, 255, 255, 0.1);
    color: #999;
}}
@keyframes fadeIn {{
    from {{
        opacity: 0;
        transform: scale(0.9);
    }}
    to {{
        opacity: 1;
        transform: scale(1);
    }}
}}
.section-title {{
    font-weight: 600;
    color: #ff9800;
    margin-bottom: 0.8rem;
    text-align: center;
    font-size: 0.95rem;
}}
</style>
</head>
<body>
    <div class="matrix-container">
        <div class="legend">
            <div class="legend-item">
                <span>{match_strength}</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background:#4CAF50;"></div>
                <span>{strong_match}</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background:#ff9800;"></div>
                <span>{medium_match}</span>
            </div>
            <div class="legend-item">
                <div class="legend-color" style="background:rgba(255,255,255,0.1);"></div>
                <span>{weak_match}</span>
            </div>
        </div>

        <div class="matrix-layout">
            <!-- Player phrases (left column) -->
            <div class="player-list">
                <div class="section-title" title="{player_concepts_tooltip}" style="cursor:help;">{player_concepts} ℹ️</div>
    """

    # Add player phrases with row labels (A, B, C...)
    for i, phrase in enumerate(cand_phrases):
        label = row_labels[i]
        delay = i * 0.1
        html += f"""
                <div class="phrase-item player" style="animation-delay:{delay}s;">
                    <span class="phrase-label">{label}</span>{phrase}
                </div>
        """

    html += f"""
            </div>

            <!-- Similarity matrix (center) -->
            <div>
                <div class="section-title" title="{similarity_matrix_tooltip}" style="cursor:help;">{similarity_matrix_title} ℹ️</div>
                <div class="heatmap" style="grid-template-columns: repeat({n_ref}, 1fr); grid-template-rows: repeat({n_cand}, 1fr);">
    """

    # Generate heatmap cells
    for i in range(n_cand):
        for j in range(n_ref):
            sim = sim_matrix[i, j]
            sim_pct = int(sim * 100)

            # Determine cell class
            if sim >= 0.85:
                cell_class = "strong"
            elif sim >= threshold:
                cell_class = "medium"
            else:
                cell_class = "weak"

            delay = (i * n_ref + j) * 0.02  # Stagger animation
            html += f"""
                    <div class="heatmap-cell {cell_class}"
                         style="animation-delay:{delay}s;"
                         title="{row_labels[i]} → {col_labels[j]}: {sim_pct}%">
                        {sim_pct}
                    </div>
            """

    html += f"""
                </div>
            </div>

            <!-- Reference phrases (right column) -->
            <div class="ref-list">
                <div class="section-title" title="{reference_concepts_tooltip}" style="cursor:help;">{reference_concepts} ℹ️</div>
    """

    # Add reference phrases with column labels (1, 2, 3...)
    for i, phrase in enumerate(ref_phrases):
        label = col_labels[i]
        delay = i * 0.1
        html += f"""
                <div class="phrase-item reference" style="animation-delay:{delay}s;">
                    <span class="phrase-label ref">{label}</span>{phrase}
                </div>
        """

    html += """
            </div>
        </div>
    </div>
</body>
</html>
    """

    return html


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

.rules-box {
    background: linear-gradient(135deg, rgba(255, 152, 0, 0.15) 0%, rgba(255, 152, 0, 0.05) 100%);
    border: 2px solid rgba(255, 152, 0, 0.4);
    border-radius: 12px;
    padding: 1.5rem;
    margin: 1.5rem 0;
    box-shadow: 0 4px 12px rgba(255, 152, 0, 0.2);
}

.rules-box-animated {
    animation: slideUpWaooh 1.2s cubic-bezier(0.34, 1.56, 0.64, 1);
}

.rules-box-disappear {
    animation: fadeOutDown 0.8s cubic-bezier(0.55, 0.085, 0.68, 0.53) forwards;
}

@keyframes slideUpWaooh {
    0% {
        transform: translateY(100vh) scale(0.8);
        opacity: 0;
    }
    60% {
        transform: translateY(-20px) scale(1.05);
        opacity: 1;
    }
    80% {
        transform: translateY(10px) scale(0.98);
    }
    100% {
        transform: translateY(0) scale(1);
        opacity: 1;
    }
}

@keyframes fadeOutDown {
    0% {
        transform: translateY(0) scale(1);
        opacity: 1;
    }
    100% {
        transform: translateY(50px) scale(0.95);
        opacity: 0;
    }
}

.rules-box h3 {
    color: #ff9800;
    margin-top: 1rem;
    margin-bottom: 0.5rem;
}

.rules-box h3:first-child {
    margin-top: 0;
}

.rules-box p:first-of-type {
    font-size: 1.15rem;
    line-height: 1.6;
    font-weight: 500;
}

.sidebar-footer {
    position: fixed;
    bottom: 0;
    left: 0;
    width: 100%;
    padding: 1rem;
    background-color: rgba(17, 24, 39, 0.95);
    border-top: 1px solid rgba(255, 255, 255, 0.1);
    font-size: 0.75rem;
    opacity: 0.9;
}

.sidebar-footer .version {
    color: #ff9800;
    font-weight: 600;
}

.sidebar-footer .author-name {
    color: #f9fafb;
    font-weight: 500;
}

.countdown-circle {
    position: fixed;
    bottom: 2rem;
    right: 2rem;
    width: 80px;
    height: 80px;
    z-index: 1000;
}

.countdown-svg {
    transform: rotate(-90deg);
    width: 100%;
    height: 100%;
}

.countdown-circle-bg {
    fill: none;
    stroke: rgba(255, 152, 0, 0.2);
    stroke-width: 6;
}

.countdown-circle-progress {
    fill: none;
    stroke: #ff9800;
    stroke-width: 6;
    stroke-linecap: round;
    transition: stroke-dashoffset 0.1s linear;
}

.countdown-text {
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    font-size: 1.5rem;
    font-weight: 700;
    color: #ff9800;
    text-shadow: 0 2px 4px rgba(0, 0, 0, 0.5);
}

/* Concept Animation Styles */
.concept-animation-container {
    background: linear-gradient(135deg, rgba(255, 152, 0, 0.05), rgba(255, 152, 0, 0.02));
    border: 1px solid rgba(255, 152, 0, 0.2);
    border-radius: 12px;
    padding: 1.5rem;
    margin: 1rem 0;
}

.concept-flow-legend {
    display: flex;
    gap: 1.5rem;
    margin-bottom: 1rem;
    font-size: 0.85rem;
    justify-content: center;
    flex-wrap: wrap;
}

.legend-item {
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

.legend-color {
    width: 20px;
    height: 3px;
    border-radius: 2px;
}

.concept-flow {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 2rem;
    align-items: start;
}

.concept-column {
    display: flex;
    flex-direction: column;
    gap: 0.8rem;
}

.concept-card {
    background: rgba(31, 41, 51, 0.7);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
    padding: 0.8rem;
    font-size: 0.9rem;
    line-height: 1.5;
    opacity: 0;
    animation: fadeSlideIn 0.5s ease forwards;
}

.concept-card.player {
    border-left: 3px solid #ff9800;
}

.concept-card.reference {
    border-right: 3px solid #4CAF50;
}

.concept-words {
    color: #ff9800;
    font-weight: 600;
    font-size: 0.85rem;
    margin-top: 0.4rem;
}

.connections-svg {
    position: relative;
    min-width: 60px;
}

.connection-line {
    stroke-width: 2;
    fill: none;
    stroke-dasharray: 1000;
    stroke-dashoffset: 1000;
    animation: drawLine 1s ease forwards;
}

.connection-strong {
    stroke: #4CAF50;
    opacity: 0.9;
}

.connection-medium {
    stroke: #ff9800;
    opacity: 0.7;
}

.connection-weak {
    stroke: #666;
    opacity: 0.4;
}

@keyframes fadeSlideIn {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes drawLine {
    to {
        stroke-dashoffset: 0;
    }
}

.column-title {
    font-weight: 600;
    color: #ff9800;
    margin-bottom: 0.5rem;
    text-align: center;
    font-size: 1rem;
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
    if "rules_disappearing" not in st.session_state:
        st.session_state.rules_disappearing = False
    if "show_human_highlight" not in st.session_state:
        st.session_state.show_human_highlight = False
    if "show_ai_highlight" not in st.session_state:
        st.session_state.show_ai_highlight = False
    if "show_correspondence" not in st.session_state:
        st.session_state.show_correspondence = False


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
    version = load_version()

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
        # Language selection with flags
        lang_options = {lang["id"]: lang["label"] for lang in config["supported_languages"]}
        current_lang = st.selectbox(
            t("language", config["default_language"]),
            options=list(lang_options.keys()),
            format_func=lambda x: f"{t('flag', x)} {lang_options[x]}",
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
            st.session_state.rules_disappearing = False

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

        # Sidebar footer with version and author
        st.markdown("---")
        st.markdown(
            f"""
            <div style="margin-top: 2rem; padding: 0.5rem 0; font-size: 0.8rem; opacity: 0.8;">
                <div style="margin-bottom: 0.3rem;">
                    <span style="color: #ff9800; font-weight: 600;">{t("version", current_lang)}:</span>
                    <span style="color: #f9fafb;">{version}</span>
                </div>
                <div style="color: #f9fafb; font-size: 0.75rem;">
                    Olivier Vitrac, PhD, HDR<br/>
                    <a href="mailto:olivier.vitrac@adservio.fr" style="color: #ff9800; text-decoration: none;">
                        olivier.vitrac@adservio.fr
                    </a>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # ========================================
    # Main Content
    # ========================================

    # Check if we have a text loaded
    if st.session_state.current_chunk is None:
        st.info(t("new_text", current_lang) + " 👈")

        # Show game rules at startup
        st.markdown(
            f'<div class="rules-box">{GAME_RULES[current_lang]}</div>',
            unsafe_allow_html=True
        )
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
        # Clean and add ellipsis to the text before displaying
        cleaned_chunk = su.clean_wikipedia_text(st.session_state.current_chunk)
        display_chunk = add_display_ellipsis(cleaned_chunk)
        st.markdown(
            f'<div class="wikichunk">{display_chunk}</div>',
            unsafe_allow_html=True
        )

        # Calculate remaining time and show countdown circle
        elapsed = time.time() - st.session_state.display_started_at
        remaining = max(0, st.session_state.display_duration - elapsed)
        progress_percent = (remaining / st.session_state.display_duration) * 100

        # SVG circle parameters
        radius = 34
        circumference = 2 * 3.14159 * radius
        stroke_dashoffset = circumference * (1 - progress_percent / 100)

        # Display countdown circle
        st.markdown(
            f"""
            <div class="countdown-circle">
                <svg class="countdown-svg" viewBox="0 0 80 80">
                    <circle class="countdown-circle-bg" cx="40" cy="40" r="{radius}"></circle>
                    <circle class="countdown-circle-progress" cx="40" cy="40" r="{radius}"
                            stroke-dasharray="{circumference}"
                            stroke-dashoffset="{stroke_dashoffset}"></circle>
                </svg>
                <div class="countdown-text">{int(remaining)}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Auto-refresh to update countdown and hide text when time expires
        time.sleep(0.1)
        st.rerun()

    elif st.session_state.round_started:
        st.warning(t("times_up", current_lang))

    # Start button - show BEFORE round starts
    if not st.session_state.round_started:
        # Show animated rules BEFORE pressing Démarrer
        st.markdown(
            f'<div class="rules-box rules-box-animated">{GAME_RULES[current_lang]}</div>',
            unsafe_allow_html=True
        )

        if st.button(t("start_round", current_lang), use_container_width=True, type="primary"):
            # Start the round - rules will disappear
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

    # Cheat button: allow user to revise summary and recalculate analysis
    # Only show if human has already submitted and AI summary exists
    if st.session_state.human_submitted and st.session_state.ai_summary is not None:
        cheat_col1, cheat_col2 = st.columns([3, 1])
        with cheat_col2:
            if st.button(
                t("cheat_button", current_lang),
                key="btn_cheat",
                help=t("cheat_tooltip", current_lang),
                use_container_width=True
            ):
                # Update human summary from current text area value
                st.session_state.human_summary = human_summary_input

                # Reset semantic analysis states (force recalculation)
                st.session_state.show_human_highlight = False
                st.session_state.show_ai_highlight = False
                st.session_state.show_correspondence = False

                # Trigger rerun to recalculate scores
                st.rerun()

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

    # Determine reference text based on configuration
    sem_config = config.get("semantics", {})
    if sem_config.get("reference_source", "internal") == "internal":
        ref_text = st.session_state.ai_internal_summary or ""
    else:
        ref_text = st.session_state.current_chunk or ""

    human_text = st.session_state.human_summary or ""
    ai_text = st.session_state.ai_summary or ""

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {t('human_col', current_lang)}")

        # Highlight button for human summary (only if semantics enabled)
        if sem_config:
            if st.button(t("highlight_human", current_lang), key="btn_highlight_human"):
                st.session_state.show_human_highlight = not st.session_state.show_human_highlight
                st.rerun()

            if st.session_state.show_human_highlight and human_text:
                html = su.highlight_semantic_matches_html(
                    ref_text,
                    human_text,
                    threshold=sem_config.get("similarity_threshold", 0.7)
                )
                st.markdown(html, unsafe_allow_html=True)
            else:
                st.write(human_text or "—")
        else:
            st.write(human_text or "—")

    with col2:
        st.markdown(f"### {t('ai_col', current_lang)}")

        # Highlight button for AI summary (only if semantics enabled)
        if sem_config:
            if st.button(t("highlight_ai", current_lang), key="btn_highlight_ai"):
                st.session_state.show_ai_highlight = not st.session_state.show_ai_highlight
                st.rerun()

            if st.session_state.show_ai_highlight and ai_text:
                html = su.highlight_semantic_matches_html(
                    ref_text,
                    ai_text,
                    threshold=sem_config.get("similarity_threshold", 0.7)
                )
                st.markdown(html, unsafe_allow_html=True)
            else:
                st.write(ai_text or "—")
        else:
            st.write(ai_text or "—")

    # ========================================
    # Semantic Scoreboard
    # ========================================

    if sem_config and (human_text or ai_text):
        st.markdown("---")
        st.markdown(f"### {t('semantic_scoreboard', current_lang)}")

        # Compute semantic scores
        weights = sem_config.get("weights", {"alpha": 0.4, "beta": 0.3, "gamma": 0.3})
        metrics_h = su.semantic_score(
            ref_text,
            human_text,
            alpha=weights.get("alpha", 0.4),
            beta=weights.get("beta", 0.3),
            gamma=weights.get("gamma", 0.3),
            threshold=sem_config.get("similarity_threshold", 0.7),
            target_words=sem_config.get("target_word_count", 50)
        )
        metrics_ai = su.semantic_score(
            ref_text,
            ai_text,
            alpha=weights.get("alpha", 0.4),
            beta=weights.get("beta", 0.3),
            gamma=weights.get("gamma", 0.3),
            threshold=sem_config.get("similarity_threshold", 0.7),
            target_words=sem_config.get("target_word_count", 50)
        )

        # Display score table with proper HTML formatting
        table_html = build_score_table_html(metrics_h, metrics_ai, current_lang)
        st.markdown(table_html, unsafe_allow_html=True)

        # Display winner message
        score_diff = metrics_h["final_score"] - metrics_ai["final_score"]
        if score_diff > 2:
            st.success(t("human_wins", current_lang))
        elif score_diff < -2:
            st.info(t("ai_wins", current_lang))
        else:
            st.warning(t("tie", current_lang))

    # ========================================
    # Correspondence Analysis Visualization
    # ========================================

    if sem_config and (human_text or ai_text):
        st.markdown("---")

        # Single button for correspondence analysis
        if st.button(t("correspondence_analysis", current_lang), key="btn_correspondence"):
            st.session_state.show_correspondence = not st.session_state.get("show_correspondence", False)
            st.rerun()

        # Show correspondence analyses if toggled
        if st.session_state.get("show_correspondence", False):
            # Human vs Reference Analysis
            if human_text:
                st.markdown(f"### {t('human_correspondence_title', current_lang)}")
                anim_html = build_concept_animation_html(
                    player_text=human_text,
                    ref_text=ref_text,
                    player_name="human",
                    lang=current_lang,
                    threshold=sem_config.get("similarity_threshold", 0.7)
                )
                # Use components.html for better HTML rendering
                # Height adjusted for matrix layout
                components.html(anim_html, height=550, scrolling=True)

            # AI vs Reference Analysis
            if ai_text:
                st.markdown(f"### {t('ai_correspondence_title', current_lang)}")
                anim_html = build_concept_animation_html(
                    player_text=ai_text,
                    ref_text=ref_text,
                    player_name="ai",
                    lang=current_lang,
                    threshold=sem_config.get("similarity_threshold", 0.7)
                )
                # Use components.html for better HTML rendering
                # Height adjusted for matrix layout
                components.html(anim_html, height=550, scrolling=True)

    # Show original text expander
    with st.expander(t("show_original", current_lang)):
        st.markdown(f"#### {t('original_text_title', current_lang)}")
        # Clean and add ellipsis to the text before displaying
        cleaned_chunk = su.clean_wikipedia_text(st.session_state.current_chunk)
        display_chunk = add_display_ellipsis(cleaned_chunk)
        st.markdown(
            f'<div class="wikichunk">{display_chunk}</div>',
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
