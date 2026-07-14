"""
entities.py
------------
Extracts important named entities (people, organizations, locations,
dates, monetary values, etc.) from a news article using spaCy.
"""

import streamlit as st
import spacy
from spacy.cli import download as spacy_download

from config import SPACY_MODEL

# Entity labels we care most about for news articles, with friendly names
RELEVANT_LABELS = {
    "PERSON": "People",
    "ORG": "Organizations",
    "GPE": "Locations",
    "LOC": "Locations",
    "DATE": "Dates",
    "MONEY": "Monetary Values",
    "EVENT": "Events",
    "NORP": "Groups / Nationalities",
    "LAW": "Laws",
    "PERCENT": "Percentages",
}


@st.cache_resource(show_spinner=False)
def load_spacy_model():
    try:
        return spacy.load(SPACY_MODEL)
    except OSError:
        # Auto-download the model the first time the app runs
        spacy_download(SPACY_MODEL)
        return spacy.load(SPACY_MODEL)


def extract_entities(text: str):
    """
    Returns a dict grouped by friendly category name, e.g.:
    {
        "People": ["Joe Biden", "Elon Musk"],
        "Organizations": ["NASA", "Google"],
        ...
    }
    """
    nlp = load_spacy_model()
    doc = nlp(text)

    grouped = {}
    for ent in doc.ents:
        category = RELEVANT_LABELS.get(ent.label_)
        if not category:
            continue
        grouped.setdefault(category, set()).add(ent.text.strip())

    # Convert sets to sorted lists for stable, de-duplicated display
    return {cat: sorted(vals) for cat, vals in grouped.items()}
