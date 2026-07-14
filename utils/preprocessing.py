"""
preprocessing.py
-----------------
NLP preprocessing utilities: text cleaning, sentence tokenization,
and chunking long articles into model-friendly pieces.
"""

import re
import nltk

# Ensure required NLTK data is available (downloads only once)
for pkg in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

from nltk.tokenize import sent_tokenize, word_tokenize


def clean_text(text: str) -> str:
    """Remove extra whitespace, weird unicode artifacts, and boilerplate."""
    if not text:
        return ""
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text)               # collapse whitespace
    text = re.sub(r"http\S+|www\.\S+", "", text)     # strip URLs
    text = re.sub(r"\[.*?\]", "", text)              # strip [tags]
    return text.strip()


def sentence_tokenize(text: str):
    """Split cleaned text into sentences."""
    try:
        return sent_tokenize(text)
    except Exception:
        # Fallback naive splitter if NLTK data isn't available
        return re.split(r"(?<=[.!?])\s+", text)


def word_count(text: str) -> int:
    return len(text.split())


def chunk_text(text: str, max_words: int = 500):
    """
    Split a long article into chunks of roughly `max_words` words,
    breaking on sentence boundaries so summarization models (which have
    limited input length) can process the whole article piece by piece.
    """
    sentences = sentence_tokenize(text)
    chunks, current, current_len = [], [], 0

    for sent in sentences:
        n = len(sent.split())
        if current_len + n > max_words and current:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sent)
        current_len += n

    if current:
        chunks.append(" ".join(current))

    return chunks if chunks else [text]


def preprocess_article(raw_text: str, max_words: int = 500):
    """
    Full preprocessing pipeline: clean text, then chunk it.
    Returns (cleaned_text, list_of_chunks).
    """
    cleaned = clean_text(raw_text)
    chunks = chunk_text(cleaned, max_words=max_words)
    return cleaned, chunks
