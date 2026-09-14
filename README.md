# Sentiment Analysis by Ollama + LangChain + Chroma

A sentiment analysis application for pizza restaurant reviews built with Ollama, LangChain, and ChromaDB.

## Features

- Classify reviews as positive or negative using Ollama
- Search reviews by sentiment
- Filter reviews by sentiment (positive, negative, neutral)
- Add new reviews and classify them automatically
- Web-based chat interface powered by Streamlit

## Prerequisites

- Python 3.10+
- Ollama installed and running
- Required Ollama models: `llama3.2` and `mxbai-embed-large`

## Setup

1. Install Ollama models:
   ```bash
   ollama pull llama3.2
   ollama pull mxbai-embed-large
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

## Usage

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## How It Works

1. Reviews are loaded from `sentiment_reviews.csv`
2. Each review is embedded using `mxbai-embed-large` and stored in ChromaDB
3. Ollama (`llama3.2`) classifies each review as positive, negative, or neutral based on the rating
4. The sentiment label is stored in the document metadata
5. Users can search and filter reviews by sentiment through the web interface

## Configuration

All configuration is done via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_NAME` | `llama3.2` | Ollama model for generation |
| `EMBEDDING_MODEL` | `mxbai-embed-large` | Ollama model for embeddings |
| `TOP_K` | `5` | Number of retrieved reviews |
| `PERSIST_DIR` | `./chroma_sentiment_db` | ChromaDB persistence directory |

## Data

The dataset contains 662 pizza restaurant reviews with the following fields:

- `Title` - Review title
- `Review` - Review text
- `Rating` - Rating from 1 to 5
- `Date` - Review date
- `Sentiment` - Classified sentiment (positive, negative, neutral)

## License

MIT