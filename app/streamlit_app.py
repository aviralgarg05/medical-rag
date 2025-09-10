import streamlit as st
from src.config import settings
from src.faq_datasets import ensure_dirs, try_load_hf_medquad, save_processed
from pathlib import Path
import json
from src.rag_engine import RAGEngine

st.set_page_config(page_title="Medical FAQ Chatbot", page_icon="🩺", layout="wide")

st.title("🩺 Medical FAQ Chatbot (RAG: Gemini + Chroma)")
st.caption("Educational demo only — not medical advice. Consult a healthcare professional.")

if not settings.gemini_api_key:
    st.error("Missing GEMINI_API_KEY. Set it in your .env file.")

engine = RAGEngine()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top K", 1, 10, settings.top_k)
    if st.button("Reload index"):
        st.session_state["force_reload"] = True
    if st.button("Rebuild index (reset)"):
        try:
            items = []
            path = Path("data/processed/faq.jsonl")
            if path.exists():
                with path.open() as f:
                    for line in f:
                        items.append(json.loads(line))
            engine.reset_index()
            if items:
                engine.build_or_load(items)
            st.success("Index reset and rebuilt.")
        except Exception as e:
            st.error(f"Reset error: {e}")
    if st.button("Download web dataset (MedQuAD) & Rebuild"):
        try:
            ensure_dirs()
            df = try_load_hf_medquad()
            if df is None or df.empty:
                st.error("Failed to download dataset from web.")
            else:
                out = save_processed(df)
                items = []
                import json
                with open(out) as f:
                    for line in f:
                        items.append(json.loads(line))
                engine.reset_index()
                engine.build_or_load(items)
                st.success(f"Indexed {len(items)} items from web dataset.")
        except Exception as e:
            st.error(f"Download/index error: {e}")

# Lazy-load processed data for a cold start index if vectorstore is empty
def _load_processed_items():
    path = Path("data/processed/faq.jsonl")
    if not path.exists():
        return []
    items = []
    with path.open() as f:
        for line in f:
            items.append(json.loads(line))
    return items

if st.session_state.get("force_reload"):
    items = _load_processed_items()
    if items:
        engine.build_or_load(items)
    st.session_state["force_reload"] = False

query = st.text_input("Ask a medical question:", placeholder="What are the early symptoms of diabetes?")

if st.button("Ask") and query.strip():
    try:
        result = engine.query(query, top_k=top_k)
        st.session_state.chat_history.append((query, result))
    except Exception as e:
        st.error(f"Error: {e}")

for q, res in st.session_state.chat_history[::-1]:
    with st.expander(q, expanded=False):
        st.markdown(res["answer"]) 
        with st.popover("Show sources"):
            for i, src in enumerate(res["sources"], start=1):
                st.write(f"{i}. {src}")
        with st.popover("Show retrieved chunks"):
            for i, ch in enumerate(res["retrieved"], start=1):
                st.write(f"{i}. {ch[:500]}…")
