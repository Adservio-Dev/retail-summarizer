#!/usr/bin/env python3
"""
Pre-install script for semantic embeddings model.

Downloads and caches the multilingual sentence transformer model
to ensure zero-latency startup during exhibition demos.

Author: Olivier Vitrac, PhD, HDR
Email: olivier.vitrac@adservio.fr
"""

from pathlib import Path
from sentence_transformers import SentenceTransformer

# Model configuration
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_DIR = Path("models/embeddings")


def main():
    """
    Download and cache the embedding model.
    """
    print(f"📦 Pre-installing semantic embeddings model...")
    print(f"   Model: {MODEL_NAME}")
    print(f"   Cache directory: {MODEL_DIR.absolute()}")
    print()

    # Create cache directory
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"✓ Cache directory created: {MODEL_DIR}")

    # Download and cache model
    print(f"⬇️  Downloading model (this may take a few minutes)...")
    model = SentenceTransformer(MODEL_NAME, cache_folder=str(MODEL_DIR))
    print(f"✓ Model downloaded and cached")

    # Validate model works
    print(f"🔍 Validating model...")
    test_sentences = [
        "This is a test sentence in English.",
        "Ceci est une phrase de test en français."
    ]
    embeddings = model.encode(test_sentences, convert_to_numpy=True)
    print(f"✓ Model validated: generated {embeddings.shape[0]} embeddings of dimension {embeddings.shape[1]}")

    print()
    print(f"✅ Semantic embeddings model ready for offline use!")
    print(f"   The app will load instantly without network access.")


if __name__ == "__main__":
    main()
