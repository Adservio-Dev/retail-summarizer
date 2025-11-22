#!/usr/bin/env python3
"""
Semantic comparison utilities for text analysis.

This module provides semantic similarity scoring, concept highlighting,
and comprehensive metrics for comparing abstracts against reference texts.

Uses multilingual sentence embeddings for FR/EN support.

Author: Olivier Vitrac, PhD, HDR
Email: olivier.vitrac@adservio.fr
"""

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

# ==============================================================================
# Configuration
# ==============================================================================

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MODEL_DIR = Path("models/embeddings")


# ==============================================================================
# Model Loading (Singleton Pattern)
# ==============================================================================

@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Lazy-load and cache the sentence embedding model.

    Returns:
        SentenceTransformer: Cached multilingual embedding model
    """
    return SentenceTransformer(
        DEFAULT_MODEL_NAME,
        cache_folder=str(DEFAULT_MODEL_DIR)
    )


def embed_sentences(sentences: List[str]) -> np.ndarray:
    """
    Embed a list of sentences into normalized vectors.

    Args:
        sentences: List of text sentences

    Returns:
        np.ndarray: Matrix of shape (n_sentences, embedding_dim) with normalized embeddings
    """
    if not sentences:
        return np.array([]).reshape(0, 384)  # MiniLM embedding dimension

    model = get_embedding_model()
    return model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)


# ==============================================================================
# Text Preprocessing
# ==============================================================================

def split_sentences(text: str) -> List[str]:
    """
    Split text into sentences using simple heuristics.

    Works reasonably well for FR/EN paragraphs.

    Args:
        text: Input text

    Returns:
        List[str]: List of sentences
    """
    if not text:
        return []

    # Split on '.', '!', '?' followed by whitespace
    parts = re.split(r"(?<=[\.\!\?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def tokenize_keep_punct(text: str) -> List[str]:
    """
    Split text into tokens while preserving punctuation.

    Words and punctuation are returned as separate items.

    Args:
        text: Input text

    Returns:
        List[str]: List of tokens (words and punctuation)
    """
    return re.findall(r"\w+|\W+", text)


def word_count(text: str) -> int:
    """
    Count words in text (alphanumeric tokens only).

    Args:
        text: Input text

    Returns:
        int: Number of words
    """
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", text or "")
    return len(tokens)


# ==============================================================================
# Embedding Utilities
# ==============================================================================

def sentence_mean_embedding(sentences: List[str]) -> np.ndarray:
    """
    Compute the normalized mean embedding of a list of sentences.

    Args:
        sentences: List of text sentences

    Returns:
        np.ndarray: Normalized mean embedding vector
    """
    if not sentences:
        return np.zeros((384,), dtype=float)  # MiniLM dimension

    emb = embed_sentences(sentences)
    mean = emb.mean(axis=0)
    norm = np.linalg.norm(mean)

    if norm == 0:
        return mean

    return mean / norm


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """
    Compute cosine similarity between two normalized vectors.

    Args:
        u: First vector
        v: Second vector

    Returns:
        float: Cosine similarity in [-1, 1]
    """
    return float(np.dot(u, v))


def similarity_to_percent(sim: float) -> float:
    """
    Convert similarity score from [-1, 1] to percentage [0, 100].

    Args:
        sim: Similarity score in [-1, 1]

    Returns:
        float: Percentage in [0, 100]
    """
    return max(0.0, min(100.0, 100.0 * (sim + 1.0) / 2.0))


# ==============================================================================
# Semantic Similarity Metrics
# ==============================================================================

def global_semantic_similarity(ref_text: str, cand_text: str) -> float:
    """
    Compute global semantic similarity between two texts.

    Compares the mean embeddings of all sentences.

    Args:
        ref_text: Reference text
        cand_text: Candidate text

    Returns:
        float: Cosine similarity in [-1, 1]
    """
    v_ref = sentence_mean_embedding(split_sentences(ref_text))
    v_cand = sentence_mean_embedding(split_sentences(cand_text))
    return cosine_similarity(v_ref, v_cand)


def coverage_score(ref_text: str, cand_text: str, threshold: float = 0.7) -> Dict:
    """
    Compute concept coverage: fraction of reference phrases captured by candidate.

    For each reference phrase, finds the best-matching candidate phrase.
    Coverage = fraction of reference phrases with match >= threshold.

    Uses phrase-level (not sentence-level) comparison for better granularity,
    especially when summaries compress multiple sentences into one.

    Args:
        ref_text: Reference text
        cand_text: Candidate text
        threshold: Minimum similarity to consider a concept "covered"

    Returns:
        dict: {
            "coverage": float in [0, 1],
            "per_ref_sim": List[float] of best similarities for each ref phrase
        }
    """
    # Use phrases instead of sentences for finer granularity
    p_ref = extract_key_phrases(ref_text, max_phrases=20)
    p_cand = extract_key_phrases(cand_text, max_phrases=15)

    if not p_ref:
        return {"coverage": 0.0, "per_ref_sim": []}

    model = get_embedding_model()
    E_ref = model.encode(p_ref, convert_to_numpy=True, normalize_embeddings=True)

    if not p_cand:
        return {"coverage": 0.0, "per_ref_sim": [0.0] * len(p_ref)}

    E_cand = model.encode(p_cand, convert_to_numpy=True, normalize_embeddings=True)

    # For each reference phrase, find best match in candidate
    sims = []
    for i in range(E_ref.shape[0]):
        row = E_ref[i]
        # Vectorized dot product vs all candidate phrases (embeddings normalized)
        s = float(np.max(E_cand @ row))
        sims.append(s)

    covered = sum(1 for s in sims if s >= threshold)
    coverage = covered / len(sims) if len(sims) > 0 else 0.0

    return {"coverage": coverage, "per_ref_sim": sims}


def focus_score(ref_text: str, cand_text: str, threshold: float = 0.7) -> Dict:
    """
    Compute semantic focus: fraction of candidate content aligned with reference.

    For each candidate phrase, finds the best-matching reference phrase.
    Focus = fraction of candidate phrases with match >= threshold.

    Uses phrase-level (not sentence-level) comparison for better granularity,
    especially when summaries compress multiple sentences into one.

    Args:
        ref_text: Reference text
        cand_text: Candidate text
        threshold: Minimum similarity to consider a phrase "focused"

    Returns:
        dict: {
            "focus": float in [0, 1],
            "per_cand_sim": List[float] of best similarities for each cand phrase
        }
    """
    # Use phrases instead of sentences for finer granularity
    p_ref = extract_key_phrases(ref_text, max_phrases=20)
    p_cand = extract_key_phrases(cand_text, max_phrases=15)

    if not p_cand:
        return {"focus": 0.0, "per_cand_sim": []}

    model = get_embedding_model()
    E_cand = model.encode(p_cand, convert_to_numpy=True, normalize_embeddings=True)

    if not p_ref:
        return {"focus": 0.0, "per_cand_sim": [0.0] * len(p_cand)}

    E_ref = model.encode(p_ref, convert_to_numpy=True, normalize_embeddings=True)

    # For each candidate phrase, find best match in reference
    sims = []
    for j in range(E_cand.shape[0]):
        row = E_cand[j]
        s = float(np.max(E_ref @ row))
        sims.append(s)

    focused = sum(1 for s in sims if s >= threshold)
    focus = focused / len(sims) if len(sims) > 0 else 0.0

    return {"focus": focus, "per_cand_sim": sims}


def length_penalty(text: str, target_words: int = 50) -> float:
    """
    Compute Gaussian length penalty for text.

    Penalizes texts that are too long or too short compared to target.

    Args:
        text: Input text
        target_words: Target word count

    Returns:
        float: Penalty in [0, 1], where 1 = perfect length
    """
    n = word_count(text)

    if target_words <= 0:
        return 1.0

    sigma = 0.5 * target_words
    return math.exp(-((n - target_words) ** 2) / (2 * sigma ** 2))


def semantic_score(ref_text: str,
                   cand_text: str,
                   alpha: float = 0.4,
                   beta: float = 0.3,
                   gamma: float = 0.3,
                   threshold: float = 0.7,
                   target_words: int = 50) -> Dict:
    """
    Compute comprehensive semantic score for a candidate text vs reference.

    Combines multiple metrics:
    - Global similarity (mean embedding distance)
    - Coverage (how many ref concepts are captured)
    - Focus (how much cand content is relevant)
    - Length penalty (Gaussian around target word count)

    Args:
        ref_text: Reference text
        cand_text: Candidate text
        alpha: Weight for global similarity (default 0.4)
        beta: Weight for coverage (default 0.3)
        gamma: Weight for focus (default 0.3)
        threshold: Similarity threshold for coverage/focus (default 0.7)
        target_words: Target word count for length penalty (default 50)

    Returns:
        dict: {
            "global_similarity": float in [-1, 1],
            "global_similarity_pct": float in [0, 100],
            "coverage": float in [0, 1],
            "focus": float in [0, 1],
            "length_penalty": float in [0, 1],
            "final_score": float in [0, 100],
            "per_ref_sim": List[float],
            "per_cand_sim": List[float],
            "word_count": int
        }
    """
    # Handle empty candidate text
    wc = word_count(cand_text)
    if wc == 0:
        return {
            "global_similarity": 0.0,
            "global_similarity_pct": 0.0,
            "coverage": 0.0,
            "focus": 0.0,
            "length_penalty": 0.0,
            "final_score": 0.0,
            "per_ref_sim": [],
            "per_cand_sim": [],
            "word_count": 0,
        }

    g = global_semantic_similarity(ref_text, cand_text)
    cov = coverage_score(ref_text, cand_text, threshold=threshold)
    foc = focus_score(ref_text, cand_text, threshold=threshold)
    lp = length_penalty(cand_text, target_words=target_words)

    # Weighted combination of metrics
    raw = alpha * g + beta * cov["coverage"] + gamma * foc["focus"]
    base_pct = similarity_to_percent(raw)
    final_score = base_pct * lp

    return {
        "global_similarity": g,
        "global_similarity_pct": similarity_to_percent(g),
        "coverage": cov["coverage"],
        "focus": foc["focus"],
        "length_penalty": lp,
        "final_score": final_score,
        "per_ref_sim": cov["per_ref_sim"],
        "per_cand_sim": foc["per_cand_sim"],
        "word_count": wc,
    }


# ==============================================================================
# Visual Highlighting
# ==============================================================================

# Stopwords to exclude from highlighting (FR + EN)
STOPWORDS = {
    # French
    'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'au', 'aux', 'à', 'et', 'ou',
    'mais', 'pour', 'dans', 'par', 'sur', 'avec', 'sans', 'sous', 'ce', 'ces', 'cette',
    'qui', 'que', 'quoi', 'dont', 'où', 'il', 'elle', 'ils', 'elles', 'on', 'nous', 'vous',
    'je', 'tu', 'se', 'sa', 'son', 'ses', 'leur', 'leurs', 'mon', 'ma', 'mes', 'ton', 'ta', 'tes',
    'est', 'sont', 'été', 'était', 'étaient', 'a', 'ont', 'ai', 'as', 'avait', 'avaient',
    'plus', 'très', 'bien', 'aussi', 'donc', 'car', 'ne', 'pas', 'non', 'si', 'comme',
    # English
    'the', 'a', 'an', 'and', 'or', 'but', 'if', 'of', 'to', 'in', 'on', 'at', 'by', 'for',
    'with', 'from', 'as', 'is', 'was', 'are', 'were', 'been', 'be', 'have', 'has', 'had',
    'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can',
    'this', 'that', 'these', 'those', 'it', 'its', 'he', 'she', 'they', 'we', 'you', 'i',
    'his', 'her', 'their', 'our', 'your', 'my', 'not', 'no', 'yes', 'so', 'too', 'very'
}


def is_content_word(token: str) -> bool:
    """
    Check if a token is a content word (not a stopword or punctuation).

    Args:
        token: Token to check

    Returns:
        bool: True if token is a content word
    """
    # Must be alphanumeric
    if not re.match(r'\w', token):
        return False

    # Must be at least 2 characters
    if len(token) < 2:
        return False

    # Must not be a stopword
    if token.lower() in STOPWORDS:
        return False

    return True


def highlight_semantic_matches_html(ref_text: str,
                                   cand_text: str,
                                   threshold: float = 0.7) -> str:
    """
    Generate HTML with semantic highlighting for candidate text.

    Highlights tokens in candidate sentences that semantically match
    the reference text (similarity >= threshold).

    Args:
        ref_text: Reference text
        cand_text: Candidate text
        threshold: Minimum similarity to highlight (default 0.7)

    Returns:
        str: HTML-formatted text with <span> highlights
    """
    s_ref = split_sentences(ref_text)
    s_cand = split_sentences(cand_text)

    if not s_cand:
        return cand_text or ""

    if not s_ref:
        return cand_text

    E_ref = embed_sentences(s_ref)
    E_cand = embed_sentences(s_cand)

    # Precompute best similarity for each candidate sentence
    best_sim = []
    for j in range(E_cand.shape[0]):
        row = E_cand[j]
        s = float(np.max(E_ref @ row))
        best_sim.append(s)

    # Rebuild candidate text with highlighting
    highlighted_sentences = []
    for sent, sim in zip(s_cand, best_sim):
        tokens = tokenize_keep_punct(sent)

        if sim >= threshold:
            # Highlight only content words in this sentence
            h_tokens = []
            for tok in tokens:
                if is_content_word(tok):
                    h_tokens.append(
                        f'<span style="background-color:#ffb74d;'
                        f'color:#111;padding:0.08em 0.2em;'
                        f'border-radius:0.25em;font-weight:600;">{tok}</span>'
                    )
                else:
                    h_tokens.append(tok)
            highlighted_sentences.append("".join(h_tokens))
        else:
            highlighted_sentences.append(sent)

    return " ".join(highlighted_sentences)


# ==============================================================================
# Concept Matching Analysis for Animation
# ==============================================================================

def format_phrase_with_ellipsis(text: str, original_text: str, is_truncated: bool) -> str:
    """
    Add ellipsis to phrase if it was truncated, following smart rules.

    Rules:
    - Don't add "..." if already present
    - Add "..." at start if doesn't start with uppercase and was truncated
    - Add "..." at end if doesn't end with period and was truncated

    Args:
        text: The phrase text
        original_text: Original sentence before extraction
        is_truncated: Whether this phrase was truncated

    Returns:
        Formatted phrase with appropriate ellipsis
    """
    if not is_truncated or not text:
        return text

    # Check if we need leading ellipsis
    needs_leading = (
        not text.startswith('...') and
        not text.startswith('…') and
        len(text) > 0 and
        not text[0].isupper()
    )

    # Check if we need trailing ellipsis
    needs_trailing = (
        not text.endswith('...') and
        not text.endswith('…') and
        not text.endswith('.') and
        not text.endswith('!') and
        not text.endswith('?')
    )

    if needs_leading:
        text = '...' + text
    if needs_trailing:
        text = text + '...'

    return text


def clean_wikipedia_text(text: str) -> str:
    """
    Clean Wikipedia text by removing markdown artifacts, links, and metadata.

    Args:
        text: Raw Wikipedia text

    Returns:
        Cleaned text suitable for display
    """
    if not text:
        return text

    # Clean up markdown-style headers (=== Title ===, == Title ==)
    text = re.sub(r'=+\s*([^=]+?)\s*=+', r'\1.', text)

    # Clean up markdown links [text](url) -> keep only text
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

    # Remove bare URLs
    text = re.sub(r'https?://\S+', '', text)

    # Remove common Wikipedia artifacts
    text = re.sub(r'\(consulté le [^\)]+\)', '', text)  # "(consulté le...)"
    text = re.sub(r'\(en\)\s*«\s*', '', text)  # "(en) «"
    text = re.sub(r'»\s*,\s*sur le site', '', text)  # "», sur le site"

    # Clean up multiple spaces and trim
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def extract_key_phrases(text: str, max_phrases: int = 10) -> List[str]:
    """
    Extract key phrases (noun phrases, verb phrases) from text.
    Uses a simple heuristic based on content words and punctuation.

    Args:
        text: Input text
        max_phrases: Maximum number of phrases to extract

    Returns:
        List of key phrases (strings)
    """
    # Clean the text first
    text = clean_wikipedia_text(text)

    # First try splitting by major sentence boundaries
    sentences = split_sentences(text)

    phrases = []
    for sent in sentences:
        # Split sentence by commas, semicolons, but keep reasonable chunk sizes
        # Split pattern: comma, semicolon, "et", "and", "or", "ou" when followed by space
        segments = re.split(r'[,;]\s+|\s+et\s+|\s+and\s+|\s+or\s+|\s+ou\s+', sent)

        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue

            # Count content words
            tokens = tokenize_keep_punct(seg)
            content = [tok for tok in tokens if is_content_word(tok)]

            # Only keep segments with at least 2 content words
            if len(content) < 2:
                continue

            # Limit to reasonable phrase length (5-12 words)
            words = seg.split()
            if len(words) < 3:  # Too short
                continue
            elif len(words) <= 12:  # Good length
                # Check if this is a complete phrase or truncated
                is_truncated = seg != sent  # Truncated if not whole sentence
                formatted = format_phrase_with_ellipsis(seg, sent, is_truncated)
                phrases.append(formatted)
            else:  # Too long, take first 10 words
                truncated = ' '.join(words[:10])
                formatted = format_phrase_with_ellipsis(truncated, seg, True)
                phrases.append(formatted)

            if len(phrases) >= max_phrases:
                break

        if len(phrases) >= max_phrases:
            break

    # If no phrases found, fall back to whole sentences (truncated if needed)
    if not phrases:
        for sent in sentences[:max_phrases]:
            words = sent.split()
            if len(words) <= 12:
                phrases.append(sent)
            else:
                truncated = ' '.join(words[:10])
                formatted = format_phrase_with_ellipsis(truncated, sent, True)
                phrases.append(formatted)

    return phrases[:max_phrases]


def compute_phrase_similarity_matrix(ref_text: str, cand_text: str) -> Dict:
    """
    Compute full similarity matrix between all player and reference phrases.
    This shows ALL relationships (one-to-many), not just best matches.

    Args:
        ref_text: Reference text (original chunk)
        cand_text: Candidate text (player summary)

    Returns:
        dict: {
            "ref_phrases": List[str] - Reference phrases (with ellipsis)
            "cand_phrases": List[str] - Candidate phrases (with ellipsis)
            "similarity_matrix": np.ndarray - Shape (n_cand, n_ref) with similarities
            "n_cand": int - Number of candidate phrases
            "n_ref": int - Number of reference phrases
        }
    """
    ref_phrases = extract_key_phrases(ref_text, max_phrases=15)
    cand_phrases = extract_key_phrases(cand_text, max_phrases=10)

    if not ref_phrases or not cand_phrases:
        return {
            "ref_phrases": ref_phrases,
            "cand_phrases": cand_phrases,
            "similarity_matrix": np.array([[]]),
            "n_cand": len(cand_phrases),
            "n_ref": len(ref_phrases)
        }

    # Get embeddings
    model = get_embedding_model()
    E_ref = model.encode(ref_phrases, convert_to_numpy=True)
    E_cand = model.encode(cand_phrases, convert_to_numpy=True)

    # Normalize
    E_ref = E_ref / (np.linalg.norm(E_ref, axis=1, keepdims=True) + 1e-9)
    E_cand = E_cand / (np.linalg.norm(E_cand, axis=1, keepdims=True) + 1e-9)

    # Compute full similarity matrix: (n_cand, n_ref)
    similarity_matrix = E_cand @ E_ref.T

    return {
        "ref_phrases": ref_phrases,
        "cand_phrases": cand_phrases,
        "similarity_matrix": similarity_matrix,
        "n_cand": len(cand_phrases),
        "n_ref": len(ref_phrases)
    }


def analyze_phrase_level_matches(ref_text: str, cand_text: str, threshold: float = 0.7) -> Dict:
    """
    Analyze concept matching at the phrase level (not sentence level).

    Extracts key phrases from both texts and computes phrase-to-phrase similarities.
    This provides more granular visualization showing which specific concepts match.

    Args:
        ref_text: Reference text (original chunk)
        cand_text: Candidate text (player summary)
        threshold: Minimum similarity for a "match"

    Returns:
        dict: {
            "ref_phrases": List[str] - Reference key phrases
            "cand_phrases": List[str] - Candidate key phrases
            "phrase_matches": List[dict] - For each candidate phrase:
                {
                    "phrase": str,
                    "index": int,
                    "best_ref_idx": int or None,
                    "similarity": float,
                    "is_match": bool
                }
            "coverage": float - Fraction of reference concepts captured
        }
    """
    ref_phrases = extract_key_phrases(ref_text, max_phrases=15)
    cand_phrases = extract_key_phrases(cand_text, max_phrases=10)

    if not ref_phrases or not cand_phrases:
        return {
            "ref_phrases": ref_phrases,
            "cand_phrases": cand_phrases,
            "phrase_matches": [],
            "coverage": 0.0
        }

    # Get embeddings
    model = get_embedding_model()
    E_ref = model.encode(ref_phrases, convert_to_numpy=True)
    E_cand = model.encode(cand_phrases, convert_to_numpy=True)

    # Normalize
    E_ref = E_ref / (np.linalg.norm(E_ref, axis=1, keepdims=True) + 1e-9)
    E_cand = E_cand / (np.linalg.norm(E_cand, axis=1, keepdims=True) + 1e-9)

    # Match each candidate phrase to best reference phrase
    phrase_matches = []
    n_matched_ref = set()

    for j, phrase in enumerate(cand_phrases):
        # Compute similarity to all reference phrases
        sims = E_ref @ E_cand[j]
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        is_match = best_sim >= threshold

        if is_match:
            n_matched_ref.add(best_idx)

        phrase_matches.append({
            "phrase": phrase,
            "index": j,
            "best_ref_idx": best_idx,  # Always include best match, even if weak
            "similarity": best_sim,
            "is_match": is_match
        })

    coverage = len(n_matched_ref) / len(ref_phrases) if ref_phrases else 0.0

    return {
        "ref_phrases": ref_phrases,
        "cand_phrases": cand_phrases,
        "phrase_matches": phrase_matches,
        "coverage": coverage
    }


def analyze_concept_matches(ref_text: str, cand_text: str, threshold: float = 0.7) -> Dict:
    """
    Detailed analysis of concept matching between reference and candidate texts.

    This function computes sentence-level matches with positions and similarity scores,
    designed to drive visualization/animation showing which concepts were captured.

    Args:
        ref_text: Reference text (original chunk)
        cand_text: Candidate text (player summary)
        threshold: Minimum similarity for a "strong match"

    Returns:
        dict: {
            "ref_sentences": List[str] - Reference sentences
            "cand_sentences": List[str] - Candidate sentences
            "ref_sentence_matches": List[dict] - For each ref sentence:
                {
                    "sentence": str,
                    "index": int,
                    "best_match_idx": int or None,
                    "best_match_score": float,
                    "is_covered": bool (score >= threshold)
                }
            "cand_sentence_matches": List[dict] - For each cand sentence:
                {
                    "sentence": str,
                    "index": int,
                    "best_match_idx": int or None,
                    "best_match_score": float,
                    "is_focused": bool (score >= threshold),
                    "content_words": List[str] - Content words in sentence
                }
            "coverage": float,
            "focus": float,
            "n_ref_covered": int,
            "n_cand_focused": int
        }
    """
    s_ref = split_sentences(ref_text)
    s_cand = split_sentences(cand_text)

    # Handle empty cases
    if not s_ref:
        return {
            "ref_sentences": [],
            "cand_sentences": s_cand,
            "ref_sentence_matches": [],
            "cand_sentence_matches": [],
            "coverage": 0.0,
            "focus": 0.0,
            "n_ref_covered": 0,
            "n_cand_focused": 0
        }

    if not s_cand:
        return {
            "ref_sentences": s_ref,
            "cand_sentences": [],
            "ref_sentence_matches": [
                {
                    "sentence": sent,
                    "index": i,
                    "best_match_idx": None,
                    "best_match_score": 0.0,
                    "is_covered": False
                }
                for i, sent in enumerate(s_ref)
            ],
            "cand_sentence_matches": [],
            "coverage": 0.0,
            "focus": 0.0,
            "n_ref_covered": 0,
            "n_cand_focused": 0
        }

    # Compute embeddings
    E_ref = embed_sentences(s_ref)
    E_cand = embed_sentences(s_cand)

    # Analyze reference sentences (coverage)
    ref_matches = []
    n_covered = 0
    for i, sent in enumerate(s_ref):
        # Find best match in candidate
        sims = E_cand @ E_ref[i]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        is_covered = best_score >= threshold

        if is_covered:
            n_covered += 1

        ref_matches.append({
            "sentence": sent,
            "index": i,
            "best_match_idx": best_idx if is_covered else None,
            "best_match_score": best_score,
            "is_covered": is_covered
        })

    # Analyze candidate sentences (focus)
    cand_matches = []
    n_focused = 0
    for j, sent in enumerate(s_cand):
        # Find best match in reference
        sims = E_ref @ E_cand[j]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        is_focused = best_score >= threshold

        if is_focused:
            n_focused += 1

        # Extract content words for this sentence
        tokens = tokenize_keep_punct(sent)
        content_words = [tok for tok in tokens if is_content_word(tok)]

        cand_matches.append({
            "sentence": sent,
            "index": j,
            "best_match_idx": best_idx if is_focused else None,
            "best_match_score": best_score,
            "is_focused": is_focused,
            "content_words": content_words
        })

    coverage = n_covered / len(s_ref) if s_ref else 0.0
    focus = n_focused / len(s_cand) if s_cand else 0.0

    return {
        "ref_sentences": s_ref,
        "cand_sentences": s_cand,
        "ref_sentence_matches": ref_matches,
        "cand_sentence_matches": cand_matches,
        "coverage": coverage,
        "focus": focus,
        "n_ref_covered": n_covered,
        "n_cand_focused": n_focused
    }
