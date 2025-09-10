# RAG-based Medical FAQ Chatbot (Gemini + LlamaIndex + Chroma)

A Retrieval-Augmented Generation (RAG) chatbot that answers medical FAQ-style questions using a curated dataset and Google's Gemini models.

- Retriever: ChromaDB (local persistent)
- Embeddings: Gemini text-embedding-004
- LLM: Gemini 1.5 Flash (default)
- Framework: LlamaIndex
- UI: Streamlit and CLI

Important: This app is not medical advice. Always consult a licensed healthcare professional.

## Project structure

- `src/` — ingestion and core RAG logic
- `app/` — Streamlit app and CLI
- `data/raw/` — downloaded datasets
- `data/processed/` — normalized FAQ JSONL
- `vectorstore/` — ChromaDB persistent storage
- `.env` — your secrets (not committed). See `.env.example`.

## Quick start

1) Prerequisites
- Python 3.10+
- macOS or Linux recommended

2) Setup environment
- Create `.env` from example and add your Gemini API key

3) Install deps and build the index
- Install requirements
- Run the ingestion script to download and index dataset

4) Run UI
- Streamlit app for chat

5) Run CLI
- Command-line interface for quick Q&A

## Environment variables

Copy `.env.example` to `.env` and fill values:

- `GEMINI_API_KEY` — your Google Generative AI API key

Note: Keep your key private. Don’t commit `.env`.

## How to run (commands)

Optional but recommended: create a virtual environment.

```bash
# 1) Install dependencies
pip install -r requirements.txt

# 2) Set environment variables
cp .env.example .env
# edit .env and add your actual GEMINI_API_KEY

# 3) Build the index (downloads dataset, preprocesses, embeds, persists to Chroma)
python src/ingest.py

# 4a) Launch Streamlit UI
streamlit run app/streamlit_app.py

# 4b) Or use the CLI
python app/cli.py --query "What are the early symptoms of diabetes?"
```

## Design choices

- Dataset: Use a MedQuAD-based QA dataset via Hugging Face for open, no-login access. The ingestion script gracefully falls back if the primary dataset is unavailable.
- RAG framework: LlamaIndex offers clean abstractions and battle-tested integrations (Gemini, Chroma). We pair it with Chroma for a simple, fast local vector store.
- Prompting: A concise, citation-focused prompt with a medical disclaimer.
- UI: Streamlit for quick iteration and demo, plus a minimal CLI.

## Notes and disclaimers

- This tool is for educational purposes only and does not provide medical advice.
- Responses may be inaccurate or incomplete. Consult a qualified healthcare professional for medical guidance.

## Troubleshooting

- If ingestion fails to download the dataset, check your network and try again. You can also place a CSV/JSON of FAQs into `data/raw/` and re-run `src/ingest.py`.
- If Chroma reports dimension mismatch errors, clear `vectorstore/` and re-run `src/ingest.py` to rebuild with consistent embeddings.
