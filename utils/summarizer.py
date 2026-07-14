"""
summarizer.py
--------------
Generates concise abstractive summaries of long news articles using a
transformer summarization model (BART). Long articles are chunked and
each chunk is summarized, then the partial summaries are combined and,
if still long, summarized once more ("map-reduce" summarization).
"""

import streamlit as st
from transformers import pipeline

from config import (
    SUMMARIZATION_MODEL,
    MAX_CHUNK_WORDS,
    SUMMARY_MAX_LENGTH,
    SUMMARY_MIN_LENGTH,
)
from utils.preprocessing import chunk_text, word_count


@st.cache_resource(show_spinner=False)
def load_summarizer():
    """Load and cache the summarization pipeline (downloaded once)."""
    return pipeline("summarization", model=SUMMARIZATION_MODEL)


def _summarize_chunk(summarizer, chunk: str) -> str:
    n_words = word_count(chunk)
    # Guard against chunks shorter than the requested min_length
    max_len = min(SUMMARY_MAX_LENGTH, max(20, int(n_words * 0.6)))
    min_len = min(SUMMARY_MIN_LENGTH, max(10, int(n_words * 0.2)))
    result = summarizer(
        chunk,
        max_length=max_len,
        min_length=min_len,
        do_sample=False,
    )
    return result[0]["summary_text"]


def summarize_article(text: str, style: str = "medium") -> str:
    """
    Summarize an article.

    style: "short" | "medium" | "long" — controls target summary length.
    """
    summarizer = load_summarizer()
    chunks = chunk_text(text, max_words=MAX_CHUNK_WORDS)

    partial_summaries = [_summarize_chunk(summarizer, c) for c in chunks]
    combined = " ".join(partial_summaries)

    # If we had multiple chunks, do a second pass to fuse them into one
    # coherent summary (classic map-reduce summarization).
    if len(partial_summaries) > 1 and word_count(combined) > SUMMARY_MAX_LENGTH:
        combined = _summarize_chunk(summarizer, combined)

    # Adjust final length based on requested style by re-summarizing
    if style == "short":
        target_max, target_min = 60, 20
    elif style == "long":
        target_max, target_min = 220, 100
    else:
        target_max, target_min = 130, 50

    if word_count(combined) > target_max:
        result = summarizer(
            combined,
            max_length=target_max,
            min_length=min(target_min, target_max - 5),
            do_sample=False,
        )
        combined = result[0]["summary_text"]

    return combined.strip()
