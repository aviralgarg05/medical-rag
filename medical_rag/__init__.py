"""
Medical RAG System - Advanced Retrieval-Augmented Generation for Medical Information

A high-performance medical information retrieval system that combines multiple
retrieval methods with safety checks and intelligent caching for accurate,
fast medical query responses.

Key Features:
- Hybrid retrieval (dense + BM25 + fuzzy matching)
- Intelligent query caching with semantic similarity
- Parallel processing for optimal performance
- Safety filtering and PII protection
- Component pre-warming for instant responses

Author: Aviral Garg
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Aviral Garg"
__email__ = "aviralgarg05@gmail.com"

from .core.orchestrator import MedicalRAGOrchestrator
from .core.rag_engine import RAGEngine
from .config import settings

__all__ = [
    "MedicalRAGOrchestrator",
    "RAGEngine", 
    "settings"
]