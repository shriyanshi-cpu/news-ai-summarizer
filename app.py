"""
app.py
-------
Intelligent News Summarization & Sentiment Analysis System
=============================================================
An interactive Streamlit web app that:
  1. Accepts a news article (pasted text or URL)
  2. Preprocesses the text (NLP cleaning, tokenization, chunking)
  3. Generates a concise summary (transformer-based, abstractive)
  4. Detects overall sentiment (transformer + VADER)
  5. Extracts important named entities (spaCy NER)
  6. Extracts important keywords (YAKE)
  7. Answers user questions about the article (LLM prompt-engineering,
     with a local extractive-QA fallback)

Run with:
    streamlit run app.py
"""

import streamlit as st

from utils.preprocessing import preprocess_article, word_count
from utils.summarizer import summarize_article
from utils.sentiment import analyze_sentiment
from utils.entities import extract_entities
from utils.keywords import extract_keywords
from utils.qa import answer_question
from utils.fetcher import fetch_article_from_url
from config import ANTHROPIC_API_KEY

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Intelligent News Analyzer",
    page_icon="📰",
    layout="wide",
)

if "article_text" not in st.session_state:
    st.session_state.article_text = ""
if "article_title" not in st.session_state:
    st.session_state.article_title = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------------------------------------------------
# Sidebar: Input
# --------------------------------------------------------------------------
st.sidebar.title("📰 News Input")
input_mode = st.sidebar.radio("Choose input method:", ["Paste text", "Article URL"])

if input_mode == "Paste text":
    title_input = st.sidebar.text_input("Article title (optional)")
    text_input = st.sidebar.text_area("Paste the full article text here:", height=300)
    if st.sidebar.button("Load Article", use_container_width=True):
        if text_input.strip():
            st.session_state.article_text = text_input.strip()
            st.session_state.article_title = title_input.strip()
            st.session_state.chat_history = []
            st.sidebar.success("Article loaded!")
        else:
            st.sidebar.error("Please paste some article text first.")

else:
    url_input = st.sidebar.text_input("Paste article URL:")
    if st.sidebar.button("Fetch Article", use_container_width=True):
        if url_input.strip():
            with st.spinner("Fetching and parsing article..."):
                try:
                    data = fetch_article_from_url(url_input.strip())
                    if not data["text"]:
                        st.sidebar.error("Could not extract article text from this URL.")
                    else:
                        st.session_state.article_text = data["text"]
                        st.session_state.article_title = data["title"]
                        st.session_state.chat_history = []
                        st.sidebar.success("Article fetched successfully!")
                except Exception as e:
                    st.sidebar.error(f"Failed to fetch article: {e}")
        else:
            st.sidebar.error("Please enter a URL first.")

st.sidebar.markdown("---")
if ANTHROPIC_API_KEY:
    st.sidebar.info("🤖 LLM Q&A mode: **Claude (prompt-engineered)**")
else:
    st.sidebar.warning(
        "🤖 LLM Q&A mode: **Local extractive model**\n\n"
        "Set `ANTHROPIC_API_KEY` in a `.env` file to enable Claude-powered Q&A."
    )

# --------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------
st.title("🧠 Intelligent News Summarization & Sentiment Analysis System")
st.caption(
    "NLP preprocessing • Abstractive summarization • Sentiment detection • "
    "Named entity extraction • Keyword extraction • Prompt-engineered Q&A"
)

article_text = st.session_state.article_text

if not article_text:
    st.info("👈 Load an article from the sidebar (paste text or a URL) to get started.")
    st.stop()

if st.session_state.article_title:
    st.subheader(st.session_state.article_title)

cleaned_text, chunks = preprocess_article(article_text)
st.caption(
    f"Article length: **{word_count(cleaned_text)} words** across "
    f"**{len(chunks)} processing chunk(s)**"
)

with st.expander("📄 View original / cleaned article text"):
    st.write(cleaned_text)

tabs = st.tabs(
    ["📝 Summary", "😊 Sentiment", "🏷️ Entities", "🔑 Keywords", "💬 Ask Questions"]
)

# --- Summary tab ------------------------------------------------------
with tabs[0]:
    st.subheader("Generated Summary")
    style = st.radio(
        "Summary length:", ["short", "medium", "long"], index=1, horizontal=True
    )
    if st.button("Generate Summary", type="primary"):
        with st.spinner("Summarizing article..."):
            summary = summarize_article(cleaned_text, style=style)
        st.session_state["summary_result"] = summary

    if "summary_result" in st.session_state:
        st.success(st.session_state["summary_result"])
        st.caption(f"Summary length: {word_count(st.session_state['summary_result'])} words")

# --- Sentiment tab ------------------------------------------------------
with tabs[1]:
    st.subheader("Sentiment Analysis")
    if st.button("Analyze Sentiment", type="primary"):
        with st.spinner("Analyzing sentiment..."):
            sentiment_result = analyze_sentiment(cleaned_text)
        st.session_state["sentiment_result"] = sentiment_result

    if "sentiment_result" in st.session_state:
        res = st.session_state["sentiment_result"]
        label_emoji = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "🟡"}
        col1, col2, col3 = st.columns(3)
        col1.metric("Overall Sentiment", f"{label_emoji.get(res['label'],'')} {res['label']}")
        col2.metric("Model Confidence", f"{res['confidence']*100:.1f}%")
        col3.metric("VADER Compound Score", res["vader_compound"])

        st.markdown("**Sentence-level breakdown:**")
        for sent, lbl, score in res["per_sentence"]:
            emoji = "🟢" if lbl == "POSITIVE" else "🔴"
            st.write(f"{emoji} *{lbl}* ({score:.2f}) — {sent}")

# --- Entities tab ------------------------------------------------------
with tabs[2]:
    st.subheader("Extracted Named Entities")
    if st.button("Extract Entities", type="primary"):
        with st.spinner("Extracting entities..."):
            entities = extract_entities(cleaned_text)
        st.session_state["entities_result"] = entities

    if "entities_result" in st.session_state:
        entities = st.session_state["entities_result"]
        if not entities:
            st.write("No notable entities detected.")
        else:
            cols = st.columns(2)
            for i, (category, items) in enumerate(entities.items()):
                with cols[i % 2]:
                    st.markdown(f"**{category}**")
                    st.write(", ".join(items))

# --- Keywords tab ------------------------------------------------------
with tabs[3]:
    st.subheader("Important Keywords")
    if st.button("Extract Keywords", type="primary"):
        with st.spinner("Extracting keywords..."):
            keywords = extract_keywords(cleaned_text)
        st.session_state["keywords_result"] = keywords

    if "keywords_result" in st.session_state:
        keywords = st.session_state["keywords_result"]
        for kw, importance in keywords:
            st.progress(importance, text=f"{kw}  ({importance*100:.0f}%)")

# --- Q&A tab ------------------------------------------------------
with tabs[4]:
    st.subheader("Ask Questions About This Article")
    st.caption(
        "Uses prompt engineering to ground answers strictly in the article "
        "text (LLM mode) or extractive question-answering (local fallback)."
    )

    for q, a, engine in st.session_state.chat_history:
        st.markdown(f"**🙋 You:** {q}")
        st.markdown(f"**🤖 Answer** _(via {engine})_: {a}")
        st.markdown("---")

    question = st.text_input("Type your question about the article:", key="qa_input")
    if st.button("Get Answer", type="primary"):
        if question.strip():
            with st.spinner("Thinking..."):
                result = answer_question(cleaned_text, question.strip())
            st.session_state.chat_history.append(
                (question.strip(), result["answer"], result["engine"])
            )
            st.rerun()
        else:
            st.warning("Please type a question first.")
