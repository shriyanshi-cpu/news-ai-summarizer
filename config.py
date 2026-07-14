"""
config.py
----------
Central configuration for the Intelligent News Summarization & Sentiment
Analysis System.

Set your ANTHROPIC_API_KEY as an environment variable (or in a `.env` file
in the project root) to enable LLM-powered question answering with prompt
engineering. If no key is provided, the system automatically falls back to
a local extractive QA model, so the app still works out of the box.
"""

import os
from dotenv import load_dotenv

# Load variables from a .env file if present
load_dotenv()

# --- API Keys -----------------------------------------------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# --- Model names ----------------------------------------------------------
SUMMARIZATION_MODEL = "facebook/bart-large-cnn"
SENTIMENT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
QA_MODEL = "distilbert-base-cased-distilled-squad"
SPACY_MODEL = "en_core_web_sm"

# --- Summarization defaults -----------------------------------------------
MAX_CHUNK_WORDS = 500       # words per chunk fed to the summarizer
SUMMARY_MAX_LENGTH = 150    # max tokens of generated summary (per chunk)
SUMMARY_MIN_LENGTH = 40     # min tokens of generated summary (per chunk)

# --- Keyword extraction defaults ------------------------------------------
NUM_KEYWORDS = 10
KEYWORD_NGRAM_MAX = 2

# --- Claude model used for prompt-engineered QA (if API key is set) -------
CLAUDE_MODEL = "claude-sonnet-4-6"
