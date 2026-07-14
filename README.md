# 🧠 Intelligent News Summarization & Sentiment Analysis System

An NLP + LLM powered system that summarizes news articles, detects sentiment,
extracts entities and keywords, and answers user questions about an article —
with an interactive Streamlit web interface.

## Features

| Objective | Module | Technique |
|---|---|---|
| NLP preprocessing | `utils/preprocessing.py` | Cleaning, sentence tokenization, chunking |
| Summarization | `utils/summarizer.py` | Abstractive summarization (BART, `facebook/bart-large-cnn`) |
| Sentiment detection | `utils/sentiment.py` | DistilBERT (SST-2) + VADER |
| Entity extraction | `utils/entities.py` | spaCy NER (`en_core_web_sm`) |
| Keyword extraction | `utils/keywords.py` | YAKE |
| Question answering | `utils/qa.py` | Prompt-engineered LLM (Claude) with local extractive QA fallback |
| Web interface | `app.py` | Streamlit |

## 1. Setup

### Step 1 — Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Download the spaCy language model
```bash
python -m spacy download en_core_web_sm
```
(The app will also attempt to auto-download this the first time it runs if
you skip this step.)

### Step 4 — (Optional) Enable Claude-powered Q&A
The Q&A tab works out of the box using a local extractive QA model — no API
key required. For richer, prompt-engineered answers powered by an LLM,
create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your_api_key_here
```

If this is not set, the app automatically falls back to the local model, so
nothing breaks.

## 2. Run the app

```bash
streamlit run app.py
```

This opens the app in your browser at `http://localhost:8501`.

## 3. Usage

1. In the sidebar, either **paste an article's text** or **paste a URL** and
   click Fetch/Load.
2. Use the tabs to:
   - Generate a **Summary** (short / medium / long)
   - Run **Sentiment Analysis** (overall + sentence-level)
   - Extract **Entities** (people, organizations, locations, dates, etc.)
   - Extract **Keywords** (ranked by importance)
   - **Ask Questions** about the article in natural language

## Notes on first run

- The first time you run the app, `transformers` will download the
  summarization and sentiment models (a few hundred MB total). This requires
  an internet connection and may take a few minutes; models are cached
  afterward.
- If you have a GPU with CUDA installed, PyTorch will automatically use it
  for faster inference. Otherwise it runs fine on CPU (just slower for
  summarization).

## Project structure

```
news_ai_project/
├── app.py                  # Streamlit web interface
├── config.py                # Model names, API keys, default settings
├── requirements.txt
├── README.md
└── utils/
    ├── preprocessing.py     # Text cleaning, tokenization, chunking
    ├── summarizer.py         # Abstractive summarization
    ├── sentiment.py          # Sentiment analysis
    ├── entities.py           # Named entity recognition
    ├── keywords.py           # Keyword extraction
    ├── qa.py                 # Question answering (LLM + fallback)
    └── fetcher.py            # URL -> article text extraction
```
