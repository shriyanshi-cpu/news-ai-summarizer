"""
keywords.py
------------
Extracts the most important keywords/keyphrases from a news article
using YAKE (Yet Another Keyword Extractor) — a lightweight, unsupervised,
statistics-based method that needs no training or GPU.
"""

import yake
from config import NUM_KEYWORDS, KEYWORD_NGRAM_MAX


def extract_keywords(text: str, num_keywords: int = NUM_KEYWORDS):
    """
    Returns a list of (keyword, score) tuples sorted by relevance
    (lower YAKE score = more relevant). We invert to a 0-1 "importance"
    score for friendlier display.
    """
    kw_extractor = yake.KeywordExtractor(
        lan="en",
        n=KEYWORD_NGRAM_MAX,
        dedupLim=0.9,
        top=num_keywords,
        features=None,
    )
    raw_keywords = kw_extractor.extract_keywords(text)

    if not raw_keywords:
        return []

    scores = [score for _, score in raw_keywords]
    max_score = max(scores) if scores else 1.0

    results = []
    for kw, score in raw_keywords:
        importance = round(1 - (score / max_score) if max_score else 0, 3)
        results.append((kw, importance))

    # Sort descending by importance
    results.sort(key=lambda x: x[1], reverse=True)
    return results
