# Medical RAG Assistant (Gemini + LlamaIndex + Hybrid Retrieval)

A Retrieval-Augmented Generation assistant that answers general medical information questions using a curated FAQ dataset plus hybrid retrieval (dense + BM25 + fuzzy) and a safety layer.

> Educational use only. Not medical advice. Always consult a qualified healthcare professional.

## Key Features
- Gemini LLM + Gemini embedding model via LlamaIndex
- Hybrid retrieval: Dense vectors (Chroma) + BM25 + fuzzy similarity + reciprocal fusion
- Query analysis & expansion (lightweight intent classifier)
- Safety layer: heuristic risk detection (red flags, disallowed intents), disclaimer injection, PII scrubbing
- Structured orchestration returning answer, citations, safety diagnostics, and debug metadata
- Evaluation harness for retrieval recall proxy (`eval/retrieval_eval.py`)
- Streamlit UI + CLI

## Project Structure
```
src/
  rag_engine.py                # Original dense engine (retained)
  orchestrator.py              # High-level hybrid orchestrator
  architecture/
    safety.py                  # Safety heuristics & disclaimer
    query_classifier.py        # Intent classification & expansions
    retrievers.py              # BM25 + fuzzy utilities
  faq_datasets.py              # Dataset acquisition & normalization
  ingest.py                    # Build processed JSONL + index
app/
  streamlit_app.py             # Updated UI using orchestrator
  cli.py                       # CLI (can be adapted to orchestrator later)
eval/
  retrieval_eval.py            # Simple recall@k style evaluation
```

## Environment Variables
Copy `.env.example` to `.env`:
```
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-1.5-flash
GEMINI_EMBED_MODEL=text-embedding-004
CHROMA_DIR=vectorstore
TOP_K=4
SAFETY_MODE=on
LOW_CONFIDENCE_THRESHOLD=0.25
FUSION_BM25_WEIGHT=0.8
FUSION_DENSE_WEIGHT=1.0
FUSION_FUZZY_WEIGHT=0.6
MAX_CONTEXT_TOKENS=4000
```

## Quick Start
```bash
pip install -r requirements.txt
cp .env.example .env  # add GEMINI_API_KEY
python src/ingest.py  # generate processed data + populate vector store
streamlit run app/streamlit_app.py
```

CLI (dense engine version):
```bash
python app/cli.py --query "What are the early symptoms of diabetes?"
```

## Orchestration Flow
1. Query safety & intent classification (`safety.detect_safety`, `query_classifier.classify_and_expand`).
2. Query expansion appended as lightweight hints.
3. Dense retrieval via existing `RAGEngine` (Gemini embeddings + Chroma).
4. BM25 + fuzzy retrieval over normalized QA corpus.
5. Fusion & scoring → context selection.
6. Constrained generation prompt (no fabrication / cite only context).
7. Safety post-processing: risk messaging, blocking if disallowed, disclaimer appended.
8. PII scrubbing (basic regex) before returning.

Returned object (Streamlit uses):
```
{
  answer: str,
  citations: [ {source, score, methods, snippet} ],
  safety: { level, flags, red_flags, blocked },
  debug: { intents, expansions, dense_used, merged_candidates }
}
```

## Evaluation Harness
Run a lightweight retrieval evaluation (token-overlap proxy):
```bash
python eval/retrieval_eval.py
```
Outputs recall-like metrics comparing dense vs hybrid across k in `[1,3,5,8]`.

## Safety & Limitations
- Heuristic only; not a diagnostic system.
- High-risk / red-flag queries prompt caution and generalized guidance.
- For personal, emergency, dosage, or diagnostic requests the assistant refuses specifics.
- Expand with medical taxonomy / professional review before production.

## Extending
- Add new corpora: create loader → output normalized `question/answer/source/id` lines into `data/processed/faq.jsonl` (or augment pipeline).
- Add advanced reranker: integrate a cross-encoder and blend scores before final context selection.
- Improve safety: plug in a classifier (e.g., lightweight transformer) replacing regex lists.

## Troubleshooting
- Rebuild index: Use sidebar buttons or delete `vectorstore/` then run `src/ingest.py`.
- Dimension mismatch: Clear `vectorstore/` and re-run ingestion.
- Slow first query: warms up models and loads BM25 structure.

## Disclaimer
This application provides general educational medical information only. It does not replace professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for questions about a medical condition or emergency.
