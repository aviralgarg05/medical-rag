import streamlit as st
from src.config import settings
from src.faq_datasets import ensure_dirs, try_load_hf_medquad, save_processed
from pathlib import Path
import json
from src.orchestrator import MedicalRAGOrchestrator

st.set_page_config(page_title="Medical RAG Assistant", page_icon="🩺", layout="wide")

st.title("🩺 Medical RAG Assistant")
st.caption("Educational demo only — not medical advice. Consult a healthcare professional.")

if not settings.gemini_api_key:
    st.error("Missing GEMINI_API_KEY. Set it in your .env file.")

orchestrator = MedicalRAGOrchestrator()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top K", 1, 10, settings.top_k)
    show_debug = st.checkbox("Show debug", value=False)
    if st.button("Reload dense index"):
        st.session_state["force_reload"] = True
    if st.button("Rebuild index (reset)"):
        engine = orchestrator.engine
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
                with open(out) as f:
                    for line in f:
                        items.append(json.loads(line))
                orchestrator.engine.reset_index()
                orchestrator.engine.build_or_load(items)
                st.success(f"Indexed {len(items)} items from web dataset.")
        except Exception as e:
            st.error(f"Download/index error: {e}")

query = st.text_input("Ask a medical question:", placeholder="What are the early symptoms of diabetes?")

if st.button("Ask") and query.strip():
    try:
        res = orchestrator.answer(query)
        st.session_state.chat_history.append((query, res))
    except Exception as e:
        st.error(f"Error: {e}")

for q, res in st.session_state.chat_history[::-1]:
    level = res.safety["level"]
    color = {"safe": "#1b5e20", "caution": "#ff9800", "high_risk": "#b71c1c"}.get(level, "#607d8b")
    with st.expander(q, expanded=False):
        st.markdown(f"<div style='border-left:6px solid {color}; padding:0.5rem 1rem;'>" + res.answer + "</div>", unsafe_allow_html=True)
        st.markdown("**Citations:**")
        for c in res.citations:
            st.write(f"- ({c['score']}) {c['source']} — methods: {', '.join(c['methods'])}")
        if show_debug:
            with st.popover("Debug"):
                st.json({
                    "safety": res.safety,
                    "debug": res.debug,
                })
