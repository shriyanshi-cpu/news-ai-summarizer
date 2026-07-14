"""
qa.py
------
Answers user questions about a news article.

Two modes are supported:
1. LLM mode (preferred): if ANTHROPIC_API_KEY is configured, questions are
   answered by Claude using a carefully engineered prompt that grounds the
   answer strictly in the article text (reduces hallucination).
2. Local fallback mode: a transformer extractive QA pipeline
   (DistilBERT fine-tuned on SQuAD) finds the answer span directly in the
   article text. No API key required.
"""

import streamlit as st
from transformers import pipeline

from config import QA_MODEL, ANTHROPIC_API_KEY, CLAUDE_MODEL

# ---------------------------------------------------------------------
# Prompt template used for LLM-based question answering.
# This is the "prompt engineering" component of the assignment: it
# constrains the model to the article, asks for a direct answer, and
# requests a short justification quoting the relevant part of the text.
# ---------------------------------------------------------------------
QA_PROMPT_TEMPLATE = """You are a precise news analyst assistant. Answer the
user's question using ONLY the information contained in the article below.
If the answer cannot be found in the article, say clearly:
"The article does not provide this information."

Rules:
- Be concise (2-4 sentences maximum).
- Do not use outside knowledge or speculate.
- Where useful, briefly mention which part of the article supports your answer.

Article:
\"\"\"
{article}
\"\"\"

Question: {question}

Answer:"""


@st.cache_resource(show_spinner=False)
def load_local_qa_pipeline():
    return pipeline("question-answering", model=QA_MODEL)


def _answer_with_claude(article: str, question: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    prompt = QA_PROMPT_TEMPLATE.format(article=article[:8000], question=question)

    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(
        block.text for block in message.content if hasattr(block, "text")
    ).strip()


def _answer_with_local_model(article: str, question: str) -> str:
    qa_pipe = load_local_qa_pipeline()
    result = qa_pipe(question=question, context=article[:4000])
    answer = result.get("answer", "").strip()
    score = result.get("score", 0.0)

    if not answer or score < 0.05:
        return "The article does not provide a clear answer to this question."
    return f"{answer} (confidence: {score:.2f})"


def answer_question(article: str, question: str) -> dict:
    """
    Returns {"answer": str, "engine": "Claude (LLM)" | "Local QA model"}.
    Automatically prefers Claude if an API key is configured; otherwise
    falls back to the local extractive model so the app always works.
    """
    if ANTHROPIC_API_KEY:
        try:
            answer = _answer_with_claude(article, question)
            return {"answer": answer, "engine": "Claude (LLM, prompt-engineered)"}
        except Exception as e:
            # Graceful fallback if the API call fails for any reason
            fallback = _answer_with_local_model(article, question)
            return {
                "answer": fallback,
                "engine": f"Local QA model (Claude call failed: {e})",
            }
    else:
        answer = _answer_with_local_model(article, question)
        return {"answer": answer, "engine": "Local QA model (extractive)"}
