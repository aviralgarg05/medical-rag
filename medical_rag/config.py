import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    gemini_embed_model: str = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")
    chroma_dir: str = os.getenv("CHROMA_DIR", "vectorstore")
    top_k: int = int(os.getenv("TOP_K", "4"))
    # Hybrid weights / thresholds
    fusion_bm25_weight: float = float(os.getenv("FUSION_BM25_WEIGHT", "0.8"))
    fusion_dense_weight: float = float(os.getenv("FUSION_DENSE_WEIGHT", "1.0"))
    fusion_fuzzy_weight: float = float(os.getenv("FUSION_FUZZY_WEIGHT", "0.6"))
    max_context_tokens: int = int(os.getenv("MAX_CONTEXT_TOKENS", "4000"))
    low_confidence_threshold: float = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.25"))
    safety_mode: str = os.getenv("SAFETY_MODE", "on")
    # Cross-encoder reranker
    cross_encoder_model: str = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    cross_encoder_weight: float = float(os.getenv("CROSS_ENCODER_WEIGHT", "1.2"))
    cross_encoder_max: int = int(os.getenv("CROSS_ENCODER_MAX", "25"))
    enable_cross_encoder: str = os.getenv("ENABLE_CROSS_ENCODER", "1")
    bm25_cache_path: str = os.getenv("BM25_CACHE_PATH", "data/cache/bm25_cache.pkl")

# Keep backward compatibility
settings = Config()

# Default config instance
config = Config()
