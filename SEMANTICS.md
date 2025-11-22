# SEMANTICS — Semantic Comparison & Highlighting Module (v04 $\rightarrow$ v0.5)

This document specifies how to add **semantic comparison with embeddings** to the app (v0.4) so that:

- Two buttons allow **concept highlighting** between:
  - the **user abstract** and the **submitted text**, and  
  - the **AI abstract** and the **submitted text**.
- A **comprehensive score table** quantifies how well each abstract captures the key ideas of the submitted text.

The instructions are written for **Claude Code** so that the feature can be generated and maintained end-to-end.

---

## 1. Conceptual Overview

### 1.1. Objects in play

We assume the app (v0.4) already manages:

- `current_chunk` (or equivalent):  
  The **submitted text** (e.g. Wikipedia extract).

- `ai_internal_summary`:  
  Internal, fact-focused summary produced in **pass 1** (used as a clean representation of factual content).

- `ai_summary`:  
  Final “nice” AI abstract (pass 2).

- `human_summary`:  
  User abstract.

For semantics, we will treat:

- The **reference text** `R` as either:
  - `ai_internal_summary` (preferred: denoised factual representation), or  
  - `current_chunk` (raw submitted text), depending on configuration.
- The **candidates** `C` as:
  - `human_summary`  
  - `ai_summary`

The UI will provide **two buttons**:

1. “Highlight concepts (Human vs Text)”  
2. “Highlight concepts (AI vs Text)”

In both cases, the **reference** is the submitted text, and the **candidate** is the chosen abstract.

---

## 2. Dependencies & Installation

### 2.1. Python dependencies

Use a **small multilingual embedding model** for FR/EN:

- `sentence-transformers`
- `torch` (CPU-only is enough)
- `numpy`
- `scikit-learn` (for optional clustering / normalization)

Add or update the existing requirements file accordingly (Claude Code must merge, not overwrite, the existing `requirements.txt`):

```txt
sentence-transformers>=3.0.0
torch>=2.1.0
numpy>=1.26.0
scikit-learn>=1.4.0
```

If a separate requirements file is preferred (e.g. `requirements_semantics.txt`), Claude Code should:

- Append these lines to the main `requirements.txt`, **or**
- Reference `-r requirements_semantics.txt` from the main file.

### 2.2. Pre-install script (model download & cache)

To avoid latency during the first request and to make the app “demo-ready”, create:

- `scripts/preinstall_semantics_model.py`
- Optionally a shell wrapper `scripts/preinstall_semantics.sh`

#### `scripts/preinstall_semantics_model.py` (spec)

Responsibilities:

1. Create a local cache directory if needed (e.g. `./models/embeddings`).
2. Download and save the chosen model (`paraphrase-multilingual-MiniLM-L12-v2` or similar).
3. Optionally validate that model loading works offline.

Pseudo-code:

```python
from sentence_transformers import SentenceTransformer
from pathlib import Path

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_DIR = Path("models/embeddings")

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading / caching model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME, cache_folder=str(MODEL_DIR))
    _ = model.encode(["test"], convert_to_numpy=True)
    print("Model successfully cached.")

if __name__ == "__main__":
    main()
```

#### `scripts/preinstall_semantics.sh` (optional)

```bash
#!/usr/bin/env bash
set -e

# Activate venv/conda if needed
# source .venv/bin/activate   # or conda activate <env>

python scripts/preinstall_semantics_model.py
```

Claude Code must **make sure** this script is:

- Called in the project’s “setup” instructions,
- And can be reused in other apps (no hard-coded paths to this specific app outside project root).

------

## 3. New module: `semantics_utils.py`

Create `semantics_utils.py` at the project root (or in a `lib/` folder, but keep imports simple).

### 3.1. Model loading (singleton pattern)

We want **one model per process**, reused across calls:

```python
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_MODEL_DIR = Path("models/embeddings")

@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Lazy-load and cache the sentence embedding model.
    """
    return SentenceTransformer(
        DEFAULT_MODEL_NAME,
        cache_folder=str(DEFAULT_MODEL_DIR)
    )

def embed_sentences(sentences: list[str]) -> np.ndarray:
    """
    Return a (n, d) numpy array of embeddings.
    """
    model = get_embedding_model()
    return model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
```

### 3.2. Preprocessing & sentence splitting

Basic, language-agnostic sentence splitting:

```python
import re

def split_sentences(text: str) -> list[str]:
    """
    Rough sentence splitter for FR/EN paragraphs.
    """
    if not text:
        return []
    # Split on '.', '!', '?' with some tolerance
    parts = re.split(r"(?<=[\.\!\?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]
```

Token-level preprocessing for optional word-level highlighting:

```python
def tokenize_keep_punct(text: str) -> list[str]:
    """
    Split text into tokens while preserving punctuation.
    Words and punctuation are separate items.
    """
    return re.findall(r"\w+|\W+", text)
```

### 3.3. Semantic similarity metrics

Assume:

- `R` = reference text (submitted text or internal summary)
- `C` = candidate abstract (user or AI)

Define:

- `S_R = split_sentences(R)`
- `S_C = split_sentences(C)`
- `E_R = embed_sentences(S_R)` → matrix `(n_R, d)`
- `E_C = embed_sentences(S_C)` → `(n_C, d)`

#### 3.3.1. Global similarity

Let:

- `v_R` = mean embedding of `S_R`
- `v_C` = mean embedding of `S_C`

Since embeddings are normalized, mean and re-normalization are straightforward:

```python
def sentence_mean_embedding(sentences: list[str]) -> np.ndarray:
    if not sentences:
        return np.zeros((1,), dtype=float)
    emb = embed_sentences(sentences)
    mean = emb.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm == 0:
        return mean
    return mean / norm

def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    return float(np.dot(u, v))
```

Global score:

```python
def global_semantic_similarity(ref_text: str, cand_text: str) -> float:
    v_ref = sentence_mean_embedding(split_sentences(ref_text))
    v_cand = sentence_mean_embedding(split_sentences(cand_text))
    return cosine_similarity(v_ref, v_cand)
```

Value in `[-1, 1]`. For UI, map to `[0, 100]`:

```python
def similarity_to_percent(sim: float) -> float:
    return max(0.0, min(100.0, 100.0 * (sim + 1.0) / 2.0))
```

#### 3.3.2. Coverage of reference concepts

For each reference sentence `i`:

- Compute its embedding `e_R[i]`
- Compute similarity to each candidate sentence `e_C[j]`
- Let `s_i = max_j cosine(e_R[i], e_C[j])`

Define **coverage**:
$$
\text{coverage} = \frac{1}{n_R} \sum_{i=1}^{n_R} \mathbb{1}\{s_i \ge \tau\}
$$


with a threshold $\tau$ typically in `[0.6, 0.8]` (e.g. `0.7`).

Implementation:

```python
from typing import Dict

def coverage_score(ref_text: str, cand_text: str, threshold: float = 0.7) -> dict:
    s_ref = split_sentences(ref_text)
    s_cand = split_sentences(cand_text)

    if not s_ref:
        return {"coverage": 0.0, "per_ref_sim": []}

    E_ref = embed_sentences(s_ref)
    if not s_cand:
        return {"coverage": 0.0, "per_ref_sim": [0.0] * len(s_ref)}

    E_cand = embed_sentences(s_cand)

    # cosine similarity since embeddings are normalized
    sims = []
    for i in range(E_ref.shape[0]):
        row = E_ref[i]
        # vectorized dot product vs all candidate sentences
        s = float(np.max(E_cand @ row))
        sims.append(s)

    covered = sum(1 for s in sims if s >= threshold)
    coverage = covered / len(sims)
    return {"coverage": coverage, "per_ref_sim": sims}
```

#### 3.3.3. Focus / precision (semantic)

Define “focus” as how much the candidate content stays inside the semantic hull of the reference.

For each candidate sentence `j`:

- `t_j = max_i cosine(e_C[j], e_R[i])`

Define:

$$
\text{focus} = \frac{1}{n_C} \sum_{j=1}^{n_C} \mathbb{1}\{t_j \ge \tau\}
$$


and an average similarity for matched sentences.

```python
def focus_score(ref_text: str, cand_text: str, threshold: float = 0.7) -> dict:
    s_ref = split_sentences(ref_text)
    s_cand = split_sentences(cand_text)

    if not s_cand:
        return {"focus": 0.0, "per_cand_sim": []}

    E_cand = embed_sentences(s_cand)
    if not s_ref:
        return {"focus": 0.0, "per_cand_sim": [0.0] * len(s_cand)}

    E_ref = embed_sentences(s_ref)

    sims = []
    for j in range(E_cand.shape[0]):
        row = E_cand[j]
        s = float(np.max(E_ref @ row))
        sims.append(s)

    focused = sum(1 for s in sims if s >= threshold)
    focus = focused / len(sims)
    return {"focus": focus, "per_cand_sim": sims}
```

#### 3.3.4. Length & conciseness penalty

Define a target word count (N^*) (e.g. 40–60 words). Let `N` be the token count of `cand_text`. Use a Gaussian penalty:

$$
\text{length\_penalty} = \exp\left(-\frac{(N - N^*)^2}{2 \sigma^2}\right)
$$


with $\sigma = 0.5 N^*$ by default.

```python
def word_count(text: str) -> int:
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9']+", text or "")
    return len(tokens)

import math

def length_penalty(text: str, target_words: int = 50) -> float:
    n = word_count(text)
    if target_words <= 0:
        return 1.0
    sigma = 0.5 * target_words
    return math.exp(-((n - target_words) ** 2) / (2 * sigma ** 2))
```

#### 3.3.5. Combined score

Given:

- `global_sim` (cosine similarity),
- `coverage` (concept coverage),
- `focus` (semantic focus),
- `lp` (length_penalty),

define a composite score:

$$
S_{\text{raw}} = \alpha \cdot \text{global\_sim} + \beta \cdot \text{coverage} + \gamma \cdot \text{focus}
$$

with default weights `α = 0.4`, `β = 0.3`, `γ = 0.3`. Then:

$$
S = \text{similarity\_to\_percent}(S_{\text{raw}}) \times \text{length\_penalty}
$$

Implementation:

```python
def semantic_score(ref_text: str, cand_text: str,
                   alpha: float = 0.4,
                   beta: float = 0.3,
                   gamma: float = 0.3,
                   threshold: float = 0.7,
                   target_words: int = 50) -> dict:
    g = global_semantic_similarity(ref_text, cand_text)
    cov = coverage_score(ref_text, cand_text, threshold=threshold)
    foc = focus_score(ref_text, cand_text, threshold=threshold)
    lp = length_penalty(cand_text, target_words=target_words)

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
        "word_count": word_count(cand_text),
    }
```

------

## 4. Highlighting similar concepts (buttons & UI)

### 4.1. Concept alignment at token level

Given:

- `ref_text` (submitted text),
- `cand_text` (user or AI abstract),

we want to **highlight tokens** in the candidate that semantically match some region in the reference.

Simplification:

1. Split `ref_text` into sentences and embed.
2. For each candidate token:
   - Map token to the sentence in `cand_text` it belongs to.
   - Compute similarity between that sentence embedding and all reference sentence embeddings.
   - If `similarity >= τ_high` (e.g. 0.7), mark token as **strongly aligned**.

Implementation pattern:

```python
def highlight_semantic_matches_html(ref_text: str,
                                    cand_text: str,
                                    threshold: float = 0.7) -> str:
    s_ref = split_sentences(ref_text)
    s_cand = split_sentences(cand_text)

    if not s_cand:
        return cand_text or ""

    E_ref = embed_sentences(s_ref)
    E_cand = embed_sentences(s_cand)

    # Precompute best similarity for each candidate sentence
    best_sim = []
    for j in range(E_cand.shape[0]):
        row = E_cand[j]
        s = float(np.max(E_ref @ row))
        best_sim.append(s)

    # Now rebuild the candidate text sentence by sentence
    highlighted_sentences = []
    for sent, sim in zip(s_cand, best_sim):
        tokens = tokenize_keep_punct(sent)
        if sim >= threshold:
            # highlight every word token in this sentence
            h_tokens = []
            for tok in tokens:
                if re.match(r"\w+", tok):
                    h_tokens.append(
                        f'<span style="background-color:#ffb74d;'
                        f'color:#111;padding:0.08em 0.2em;'
                        f'border-radius:0.25em;">{tok}</span>'
                    )
                else:
                    h_tokens.append(tok)
            highlighted_sentences.append("".join(h_tokens))
        else:
            highlighted_sentences.append(sent)

    return " ".join(highlighted_sentences)
```

This is a **sentence-level** semantic mask applied at the **token level** to get a simple but clear visual effect.

### 4.2. Buttons & Streamlit integration

In `app.py`, in the comparison section, add two buttons (adapt the language FR/EN):

- `st.button("🔍 Highlight concepts (You vs Text)")`
- `st.button("🤖 Highlight concepts (AI vs Text)")`

Pseudo-code:

```python
import semantics_utils as su

ref_text = st.session_state.current_chunk or ""
human_text = st.session_state.human_summary or ""
ai_text = st.session_state.ai_summary or ""

col_h, col_a = st.columns(2)

with col_h:
    st.markdown("### 🧑‍💻 Votre résumé")
    if st.button("🔍 Highlight concepts (You vs Text)"):
        html = su.highlight_semantic_matches_html(ref_text, human_text, threshold=0.7)
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.write(human_text or "—")

with col_a:
    st.markdown("### 🤖 Résumé de l'IA")
    if st.button("🔍 Highlight concepts (IA vs Text)"):
        html = su.highlight_semantic_matches_html(ref_text, ai_text, threshold=0.7)
        st.markdown(html, unsafe_allow_html=True)
    else:
        st.write(ai_text or "—")
```

(Claude Code should adapt labels to the existing i18n system and overall style.)

------

## 5. Score Table (Comprehensive)

We want a **single, comprehensive table** comparing user vs AI along all metrics.

For each candidate (`"You"`, `"AI"`), call:

```python
metrics_h = su.semantic_score(ref_text, human_text, target_words=50)
metrics_ai = su.semantic_score(ref_text, ai_text, target_words=50)
```

Construct a dict or Pandas DataFrame:

| Metric                 | You                     | AI               | Description                                          |
| ---------------------- | ----------------------- | ---------------- | ---------------------------------------------------- |
| Final score (/100)     | `final_score`           | `final_score`    | Aggregated score with length penalty                 |
| Global similarity (%)  | `global_similarity_pct` | `...`            | Overall semantic closeness to the submitted text     |
| Concept coverage (0–1) | `coverage`              | `coverage`       | Fraction of reference concepts captured              |
| Semantic focus (0–1)   | `focus`                 | `focus`          | Fraction of candidate content aligned with reference |
| Length penalty (0–1)   | `length_penalty`        | `length_penalty` | Penalizes texts too long/short vs target             |
| Word count             | `word_count`            | `word_count`     | Number of tokens in abstract                         |

Claude Code should:

- Implement a function `build_score_table(metrics_h, metrics_ai)` returning a DataFrame.
- Render with `st.table(df)` or `st.dataframe(df)`.

Example:

```python
import pandas as pd

def build_score_table(metrics_h: dict, metrics_ai: dict) -> pd.DataFrame:
    rows = [
        ("Final score (/100)",
         metrics_h["final_score"],
         metrics_ai["final_score"]),
        ("Global similarity (%)",
         metrics_h["global_similarity_pct"],
         metrics_ai["global_similarity_pct"]),
        ("Concept coverage (0–1)",
         metrics_h["coverage"],
         metrics_ai["coverage"]),
        ("Semantic focus (0–1)",
         metrics_h["focus"],
         metrics_ai["focus"]),
        ("Length penalty (0–1)",
         metrics_h["length_penalty"],
         metrics_ai["length_penalty"]),
        ("Word count",
         metrics_h["word_count"],
         metrics_ai["word_count"]),
    ]
    df = pd.DataFrame(rows, columns=["Metric", "You", "AI"])
    return df
```

In `app.py` (here text in French, state it also in English):

```python
st.markdown("### 🏆 Semantic Scoreboard")

if human_text or ai_text:
    metrics_h = su.semantic_score(ref_text, human_text, target_words=50)
    metrics_ai = su.semantic_score(ref_text, ai_text, target_words=50)
    df_scores = build_score_table(metrics_h, metrics_ai)
    st.table(df_scores)

    if metrics_h["final_score"] > metrics_ai["final_score"] + 2:
        st.success("🎉 Votre résumé est plus proche du texte d'origine que celui de l'IA.")
    elif metrics_ai["final_score"] > metrics_h["final_score"] + 2:
        st.info("🤖 L'IA fait légèrement mieux sur ce texte. À vous de prendre votre revanche.")
    else:
        st.warning("⚖️ Match nul : vos deux résumés sont très proches sémantiquement.")
```

------

## 6. Reuse & Extension Guidelines

- The module `semantics_utils.py` must:
  - Have **no hard-coded references** to Streamlit or UI.
  - Be usable from other apps (same repo) simply via `import semantics_utils as su`.
  - Allow configuration of:
    - model name,
    - thresholds,
    - scoring weights.
- Parameters like `threshold`, `target_words`, and weights `(α, β, γ)` should be constants at top-level with possibility to override when calling `semantic_score`.
- Optional next steps (not required now, but Claude Code may structure for them):
  - Per-concept tables: list reference sentences with best-matching candidate sentences and similarity score.
  - Basic hallucination index: proportion of candidate sentences with similarity < 0.5 to *any* reference sentence.
  - Multi-language support in labels and messages, integrated with existing language selector.

------

## 7. Implementation Checklist for Claude Code

1. **Update dependencies**
   - Merge embedding-related packages into `requirements.txt` using the list above.
2. **Add pre-install script(s)**
   - Create `scripts/preinstall_semantics_model.py` as specified.
   - Optionally create `scripts/preinstall_semantics.sh`.
   - Document their usage in the main project README if needed.
3. **Create `semantics_utils.py`**
   - Implement:
     - `get_embedding_model`, `embed_sentences`
     - `split_sentences`, `tokenize_keep_punct`
     - `sentence_mean_embedding`, `cosine_similarity`, `similarity_to_percent`
     - `coverage_score`, `focus_score`, `length_penalty`, `semantic_score`
     - `highlight_semantic_matches_html`
4. **Integrate into `app.py`**
   - Import `semantics_utils` as `su`.
   - Add two buttons in the comparison area to toggle semantic highlighting:
     - “Highlight concepts (You vs Text)”
     - “Highlight concepts (AI vs Text)”
   - Use `highlight_semantic_matches_html` to generate HTML, rendered with `unsafe_allow_html=True`.
5. **Add score table**
   - Implement `build_score_table` (in `app.py` or a small helper module).
   - Render a “🏆 Semantic Scoreboard” comparing user and AI abstracts.
   - Display a short “winner” message based on `final_score`.
6. **Test with the Birchgrove example**
   - Use the provided sample text and AI abstract.
   - Verify that:
     - Semantic similarity is high.
     - Coverage/focus are close to 1.
     - Highlighting correctly marks sentences with the main facts (location, distance to Swansea, boundaries, population).

Once these steps are implemented, the app will offer:

- **Two semantic highlighters** (user vs text, AI vs text).
- A **clear, comprehensive scoreboard** to decide “who wins” on meaning, not just words.



---

## Additional specifications



# ✅ 1. Which reference text?

### **Recommendation:**

Use **`ai_internal_summary` by default** and make the choice **configurable** in `app_config.yaml`.

### Why:

- `ai_internal_summary` = cleaned, denoised, fact-only → ideal for semantic scoring.
- `current_chunk` = raw wiki → contains markup, clutter, references → noisy.
- Depending on the booth demo, you may want to show both modes later (“strict vs factual comparison”).

### Implementation:

Add to `app_config.yaml`:

```
semantics:
  reference_source: "internal"   # options: "internal", "raw"
```

Then in code:

```
if config.semantics.reference_source == "internal":
    ref_text = st.session_state.ai_internal_summary or ""
else:
    ref_text = st.session_state.current_chunk or ""
```

This keeps your Semantic Engine flexible.

------

# ✅ 2. Threshold τ = 0.7

### **Recommendation:**

Expose it in `app_config.yaml` with a sane default (0.7), **but do not expose it in the UI**.

### Why:

- Multilingual MiniLM models behave very well between 0.65–0.75.
- Different texts (FR EN Mixed) may vary slightly.
- Having it in config avoids code changes while keeping the UI uncluttered.

### Implementation:

```
semantics:
  similarity_threshold: 0.7
```

Then:

```
threshold = config.semantics.similarity_threshold
```

------

# ✅ 3. Pandas dependency

### **Recommendation:**

👉 **YES: Add pandas to requirements.txt.**

### Why:

- You already have Streamlit → rendering DataFrames is native & clean.
- The semantic scoreboard is easier to layout in Pandas.
- Pandas is standard and lightweight enough for your app (CPU-only).

### Requirements addition:

```
pandas>=2.0.0
```

If Claude Code adds this, your scoreboard code stays elegant and maintainable.

------

# ✅ 4. Target word count for penalty

### **Recommendation:**

Keep **50 words** as the target for an “ideal summary”.
 Do **not** match the wiki’s average length (~88 words).

### Why:

- The purpose of the exercise is to produce a **concise** summary, not a mirror of the source.
- 40–55 words is a very natural “tight abstract” size.
- It encourages synthesis (which is exactly the intent of your game).

### Implementation:

In `app_config.yaml`:

```
semantics:
  target_word_count: 50
```

------

# 📌 Summary of best practices

| Topic             | Recommendation                         | Reason                                 |
| ----------------- | -------------------------------------- | -------------------------------------- |
| Reference text    | **ai_internal_summary (configurable)** | Clean factual baseline                 |
| Threshold τ       | **In config (default 0.7)**            | Robustness for multilingual embeddings |
| Pandas            | **Add it to requirements**             | Clean scoreboard rendering             |
| Target word count | **50 words**                           | Encourages concise summarization       |

---

## Pandas

## 🔧 Recommended line for your `requirements.txt`

```
pandas>=2.0.0,<2.2.0
```

This is the sweet spot: modern, stable, fast, 100% Streamlit-compatible.

------

## If you want the truly safest pick:

If Claude Code needs a *fixed* version (no range), choose:

```
pandas==2.1.4
```

This version is widely used, extremely stable, and avoids all known regressions.
