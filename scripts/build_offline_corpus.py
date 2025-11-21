#!/usr/bin/env python3
"""
Build offline Wikipedia corpus for the retail-summarizer app.

Fetches random Wikipedia articles and extracts text chunks of specified length.
Saves as JSONL format for offline mode.
"""

import json
import random
import sys
import uuid
from pathlib import Path
from typing import List, Dict, Optional
import time

import typer
import wikipedia
from tqdm import tqdm
import yaml

app = typer.Typer(help="Build offline Wikipedia corpus for retail-summarizer")


def load_config() -> dict:
    """Load app configuration to get default parameters."""
    config_path = Path(__file__).parent.parent / "config" / "app_config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def extract_random_chunk(text: str, min_words: int, max_words: int) -> Optional[str]:
    """Extract a random contiguous chunk of text with word count in [min_words, max_words]."""
    words = text.split()

    if len(words) < min_words:
        return None

    # Choose random chunk size
    chunk_size = random.randint(min_words, min(max_words, len(words)))

    # Choose random starting position
    max_start = len(words) - chunk_size
    if max_start < 0:
        return None

    start_pos = random.randint(0, max_start)
    chunk_words = words[start_pos:start_pos + chunk_size]

    return " ".join(chunk_words)


def fetch_wiki_article(lang: str, retries: int = 3) -> Optional[Dict[str, str]]:
    """Fetch a random Wikipedia article and return title + text."""
    wikipedia.set_lang(lang)

    for attempt in range(retries):
        try:
            # Get a random article
            random_titles = wikipedia.random(pages=5)

            for title in random_titles:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    # Get plain text content
                    content = page.content

                    # Skip very short articles
                    if len(content.split()) < 100:
                        continue

                    return {
                        "title": page.title,
                        "text": content
                    }
                except (wikipedia.exceptions.DisambiguationError,
                        wikipedia.exceptions.PageError):
                    continue

            # If we get here, all titles failed, wait and retry
            time.sleep(1)

        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
                continue
            else:
                return None

    return None


@app.command()
def build(
    lang: str = typer.Option(
        "fr",
        help="Wikipedia language code (fr or simple for Simple English)"
    ),
    n: int = typer.Option(200, help="Number of excerpts to fetch"),
    min_words: int = typer.Option(None, help="Minimum words per chunk (from config if not set)"),
    max_words: int = typer.Option(None, help="Maximum words per chunk (from config if not set)"),
    output: Path = typer.Option(None, help="Output JSONL file (from config if not set)"),
    append: bool = typer.Option(False, help="Append to existing corpus instead of overwriting"),
):
    """
    Build offline Wikipedia corpus by fetching random articles.

    Example usage:
        python scripts/build_offline_corpus.py --lang fr --n 300
        python scripts/build_offline_corpus.py --lang simple --n 300 --append
    """
    # Load defaults from config
    config = load_config()

    if min_words is None:
        min_words = config.get("min_words", 60)
    if max_words is None:
        max_words = config.get("max_words", 120)
    if output is None:
        output_str = config.get("offline_corpus_path", "data/wiki_corpus.jsonl")
        output = Path(__file__).parent.parent / output_str

    typer.echo(f"Building corpus:")
    typer.echo(f"  Language: {lang}")
    typer.echo(f"  Target excerpts: {n}")
    typer.echo(f"  Chunk size: {min_words}-{max_words} words")
    typer.echo(f"  Output: {output}")
    typer.echo(f"  Mode: {'append' if append else 'overwrite'}")
    typer.echo()

    # Create output directory if needed
    output.parent.mkdir(parents=True, exist_ok=True)

    # Open file in append or write mode
    mode = "a" if append else "w"

    collected = 0
    attempts = 0
    max_attempts = n * 3  # Allow some failures

    with open(output, mode, encoding="utf-8") as f:
        with tqdm(total=n, desc="Collecting excerpts") as pbar:
            while collected < n and attempts < max_attempts:
                attempts += 1

                # Fetch article
                article = fetch_wiki_article(lang)
                if article is None:
                    continue

                # Extract random chunk
                chunk = extract_random_chunk(article["text"], min_words, max_words)
                if chunk is None:
                    continue

                # Create entry
                entry = {
                    "id": str(uuid.uuid4()),
                    "lang": lang,
                    "title": article["title"],
                    "text": chunk,
                    "word_count": len(chunk.split())
                }

                # Write to file
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()

                collected += 1
                pbar.update(1)

    if collected < n:
        typer.echo(f"\nWarning: Only collected {collected}/{n} excerpts after {attempts} attempts.")
        typer.echo("You may want to run again with --append to collect more.")
    else:
        typer.echo(f"\nSuccess! Collected {collected} excerpts.")

    typer.echo(f"Corpus saved to: {output}")


@app.command()
def stats(
    input_file: Path = typer.Option(None, help="Input JSONL file (from config if not set)"),
):
    """Show statistics about an existing corpus file."""
    config = load_config()

    if input_file is None:
        input_str = config.get("offline_corpus_path", "data/wiki_corpus.jsonl")
        input_file = Path(__file__).parent.parent / input_str

    if not input_file.exists():
        typer.echo(f"Error: Corpus file not found: {input_file}", err=True)
        raise typer.Exit(1)

    # Load and analyze
    entries = []
    with open(input_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))

    if not entries:
        typer.echo("Corpus is empty.")
        return

    # Compute stats
    by_lang = {}
    word_counts = []

    for entry in entries:
        lang = entry.get("lang", "unknown")
        by_lang[lang] = by_lang.get(lang, 0) + 1
        word_counts.append(entry.get("word_count", 0))

    typer.echo(f"Corpus: {input_file}")
    typer.echo(f"Total entries: {len(entries)}")
    typer.echo(f"\nBy language:")
    for lang, count in sorted(by_lang.items()):
        typer.echo(f"  {lang}: {count}")

    if word_counts:
        typer.echo(f"\nWord counts:")
        typer.echo(f"  Min: {min(word_counts)}")
        typer.echo(f"  Max: {max(word_counts)}")
        typer.echo(f"  Avg: {sum(word_counts) / len(word_counts):.1f}")


if __name__ == "__main__":
    app()
