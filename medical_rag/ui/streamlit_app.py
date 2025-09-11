import streamlit as st
import sys
from pathlib import Path

# Add the parent directory to the Python path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Lazy imports - only load heavy modules when needed
@st.cache_resource
def get_orchestrator():
    """Lazy loading for the orchestrator to reduce startup time."""
    from medical_rag.core.orchestrator import MedicalRAGOrchestrator
    orchestrator = MedicalRAGOrchestrator()
    # Pre-warm components for faster first query
    orchestrator.prewarm_components()
    return orchestrator

@st.cache_data
def get_config():
    """Lazy loading for configuration."""
    from medical_rag.config import settings
    return settings

@st.cache_data
def get_faq_functions():
    """Lazy loading for FAQ dataset functions."""
    from medical_rag.utils.faq_datasets import ensure_dirs, try_load_hf_medquad, save_processed
    return {
        'ensure_dirs': ensure_dirs,
        'try_load_hf_medquad': try_load_hf_medquad,
        'save_processed': save_processed
    }

st.set_page_config(page_title="Medical RAG Assistant", page_icon="🩺", layout="wide")

st.title("🩺 Medical RAG Assistant")
st.caption("Educational demo only — not medical advice. Consult a healthcare professional.")

# Lazy load config only when needed
config = get_config()
if not config.gemini_api_key:
    st.error("Missing GEMINI_API_KEY. Set it in your .env file.")
    st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top K", 1, 10, config.top_k)
    show_debug = st.checkbox("Show debug", value=False)
    if st.button("Reload dense index"):
        st.session_state["force_reload"] = True
    if st.button("Rebuild index (reset)"):
        orchestrator = get_orchestrator()
        engine = orchestrator.engine
        try:
            import json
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
            faq_funcs = get_faq_functions()
            orchestrator = get_orchestrator()
            faq_funcs['ensure_dirs']()
            df = faq_funcs['try_load_hf_medquad']()
            if df is None or df.empty:
                st.error("Failed to download dataset from web.")
            else:
                import json
                out = faq_funcs['save_processed'](df)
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
        orchestrator = get_orchestrator()
        
        # Create placeholder for streaming response
        response_placeholder = st.empty()
        response_placeholder.markdown("Thinking...")
        
        # Use cached method for faster responses
        res = orchestrator.answer_with_cache(query)
        
        # Display the final result with streaming effect
        response_placeholder.markdown("Complete!")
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