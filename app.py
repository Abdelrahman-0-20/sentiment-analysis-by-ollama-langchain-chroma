"""
Streamlit sentiment analysis app for pizza restaurant reviews.

Uses Ollama (llama3.2) for generation and ChromaDB with mxbai-embed-large
for retrieval. Provides a web-based interface for sentiment-based review search.
"""

import os
import logging

import streamlit as st

logger = logging.getLogger(__name__)

# ── Check dependencies early ──────────────────────
def _check_dependencies():
    """Check that all required dependencies are installed."""
    missing = []
    try:
        import langchain_ollama
    except ImportError:
        missing.append("langchain-ollama")
    try:
        import langchain_chroma
    except ImportError:
        missing.append("langchain-chroma")
    try:
        import langchain_core
    except ImportError:
        missing.append("langchain-core")
    try:
        import pandas
    except ImportError:
        missing.append("pandas")
    return missing


_missing = _check_dependencies()
if _missing:
    st.error(
        f"Missing dependencies: {', '.join(_missing)}\n\n"
        f"Install them with:\n"
        f"  pip install {' '.join(_missing)}"
    )
    st.stop()

from langchain_ollama import OllamaLLM
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from vector import (
    vector_store,
    retriever,
    search_by_sentiment,
    load_documents,
    build_vector_store,
    add_documents_to_store,
    get_retriever,
    get_sentiment_stats,
    DEFAULT_K,
    PERSIST_DIR,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Page config ──────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis",
    layout="wide",
)

# ── Configuration ────────────────────────────────
MODEL_NAME = os.environ.get("MODEL_NAME", "llama3.2")
TOP_K = int(os.environ.get("TOP_K", str(DEFAULT_K)))


def format_docs(docs) -> str:
    """Format retrieved documents into a single string for the prompt."""
    parts = []
    for i, doc in enumerate(docs, 1):
        title = doc.metadata.get("title", "Unknown")
        rating = doc.metadata.get("rating", "N/A")
        date = doc.metadata.get("date", "N/A")
        sentiment = doc.metadata.get("sentiment", "N/A")
        content = doc.page_content
        parts.append(
            f"[Review {i}] \"{title}\" (Rating: {rating}/5, Sentiment: {sentiment}, Date: {date})\n{content}"
        )
    return "\n\n".join(parts)


def build_chain(model_name=None):
    """Build the RAG chain for sentiment analysis."""
    if model_name is None:
        model_name = MODEL_NAME

    llm = OllamaLLM(model=model_name)

    template = """You are an expert at analyzing restaurant reviews and determining their sentiment.

Here are some relevant reviews:
{reviews}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {
            "reviews": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# ── Sidebar ──────────────────────────────────────
with st.sidebar:
    st.title("Settings")

    model_name = st.text_input("LLM Model", value=MODEL_NAME, key="model_name")
    top_k = st.slider("Top-K Reviews", min_value=1, max_value=20, value=TOP_K, key="top_k")

    st.markdown("---")

    # Sentiment filter
    sentiment_filter = st.selectbox(
        "Filter by Sentiment",
        options=["all", "positive", "negative", "neutral"],
        index=0,
        key="sentiment_filter",
    )

    st.markdown("---")

    # Stats section
    if st.button("Show Statistics", key="show_stats"):
        try:
            count = vector_store._collection.count() if hasattr(vector_store, "_collection") else 0
            stats = get_sentiment_stats(vector_store)
            st.metric("Total Documents", count)
            st.metric("Positive Reviews", stats.get("positive", 0))
            st.metric("Negative Reviews", stats.get("negative", 0))
            st.metric("Neutral Reviews", stats.get("neutral", 0))
            st.metric("Collection Name", COLLECTION_NAME)
            st.metric("Persist Directory", PERSIST_DIR)
            st.metric("Embedding Model", EMBEDDING_MODEL)
            st.metric("LLM Model", model_name)
        except Exception as e:
            st.error(f"Could not retrieve stats: {e}")

    st.markdown("---")

    # Reload button
    if st.button("Reload Vector Store", key="reload"):
        try:
            docs = load_documents()
            new_store = build_vector_store(documents=docs)
            st.success(f"Reloaded with {new_store._collection.count()} documents.")
        except Exception as e:
            st.error(f"Reload failed: {e}")

    st.markdown("---")

    # Add review section
    st.subheader("Add a Review")
    with st.form("add_review_form", clear_on_submit=True):
        new_title = st.text_input("Title", key="new_title")
        new_review = st.text_area("Review", key="new_review")
        new_rating = st.slider("Rating", min_value=1, max_value=5, value=4, key="new_rating")
        new_date = st.text_input("Date (YYYY-MM-DD)", value="2024-01-01", key="new_date")
        submitted = st.form_submit_button("Add Review")

        if submitted:
            if new_title and new_review:
                new_doc = Document(
                    page_content=f"{new_title} {new_review}",
                    metadata={
                        "rating": new_rating,
                        "date": new_date,
                        "title": new_title,
                        "sentiment": "positive" if new_rating >= 4 else ("negative" if new_rating <= 2 else "neutral"),
                        "source": "user_added",
                    },
                    id=f"user_{abs(hash(new_title + new_review)) % 10**8}",
                )
                added = add_documents_to_store([new_doc], vector_store)
                st.success(f"Added {added} review(s) to the vector store.")
            else:
                st.warning("Please enter both a title and a review.")


# ── Main area ────────────────────────────────────
st.title("Sentiment Analysis - Pizza Reviews")
st.markdown("Powered by Ollama + LangChain + ChromaDB")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View Sources"):
                for i, src in enumerate(message["sources"], 1):
                    meta = src["metadata"]
                    score = src.get("score")
                    score_str = f" (relevance: {score:.4f})" if score is not None else ""
                    st.write(
                        f"{i}. \"{meta.get('title', 'Unknown')}\" "
                        f"-- Rating: {meta.get('rating')}/5 "
                        f"-- Sentiment: {meta.get('sentiment')}{score_str}"
                    )

# Chat input
if prompt := st.chat_input("Ask a question about the restaurant..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    chain = build_chain(model_name=model_name)
    current_retriever = get_retriever(k=top_k)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        try:
            for chunk in chain.stream(prompt):
                full_response += chunk
                message_placeholder.markdown(full_response + " ")
        except Exception as e:
            logger.error("Error processing query: %s", e)
            full_response = (
                f"Error: {e}\n\n"
                "Make sure Ollama is running and the model is downloaded.\n"
                "You can download it with: ollama pull llama3.2"
            )
            message_placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})

    # Show sources
    try:
        filter_sentiment = None if sentiment_filter == "all" else sentiment_filter
        results_with_scores = search_by_sentiment(
            prompt, current_retriever, sentiment=filter_sentiment, max_results=top_k
        )
        if results_with_scores:
            with st.expander("View Sources"):
                for i, r in enumerate(results_with_scores, 1):
                    meta = r["metadata"]
                    score = r.get("score")
                    score_str = f" (relevance: {score:.4f})" if score is not None else ""
                    st.write(
                        f"{i}. \"{meta.get('title', 'Unknown')}\" "
                        f"-- Rating: {meta.get('rating')}/5 "
                        f"-- Sentiment: {meta.get('sentiment')}{score_str}"
                    )
    except Exception as e:
        logger.error("Error retrieving sources: %s", e)