"""
sentiment.py
-------------
Detects the overall sentiment of a news article using a transformer-based
classifier (DistilBERT fine-tuned on SST-2), cross-checked with VADER's
rule-based compound score for an interpretable numeric polarity.
"""

import streamlit as st
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import SENTIMENT_MODEL
from utils.preprocessing import sentence_tokenize


@st.cache_resource(show_spinner=False)
def load_sentiment_pipeline():
    return pipeline("sentiment-analysis", model=SENTIMENT_MODEL)


@st.cache_resource(show_spinner=False)
def load_vader():
    return SentimentIntensityAnalyzer()


def analyze_sentiment(text: str, max_sentences: int = 40):
    """
    Returns a dict with:
      - label: POSITIVE / NEGATIVE / NEUTRAL
      - confidence: transformer model confidence (0-1)
      - vader_compound: VADER compound score (-1 to 1)
      - per_sentence: list of (sentence, label, score) for the article body
    """
    clf = load_sentiment_pipeline()
    vader = load_vader()

    sentences = sentence_tokenize(text)[:max_sentences]
    if not sentences:
        sentences = [text]

    per_sentence = []
    pos, neg = 0, 0
    for sent in sentences:
        if not sent.strip():
            continue
        try:
            result = clf(sent[:512])[0]  # truncate to model max length
        except Exception:
            continue
        label, score = result["label"], result["score"]
        per_sentence.append((sent, label, score))
        if label == "POSITIVE":
            pos += 1
        else:
            neg += 1

    overall_label = "POSITIVE" if pos >= neg else "NEGATIVE"
    total = max(pos + neg, 1)
    confidence = max(pos, neg) / total

    vader_scores = vader.polarity_scores(text)
    compound = vader_scores["compound"]

    # Blend: if VADER strongly disagrees and is near-neutral, call it NEUTRAL
    if -0.05 < compound < 0.05 and abs(pos - neg) <= 1:
        overall_label = "NEUTRAL"

    return {
        "label": overall_label,
        "confidence": round(confidence, 3),
        "vader_compound": round(compound, 3),
        "positive_sentences": pos,
        "negative_sentences": neg,
        "per_sentence": per_sentence,
    }
