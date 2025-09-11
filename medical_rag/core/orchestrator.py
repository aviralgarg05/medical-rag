"""High-level Medical RAG Orchestrator combining query analysis, hybrid retrieval, safety, and answer generation."""
from __future__ import annotations
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import json
import time
from pathlib import Path

from medical_rag.config import settings
from medical_rag.core.intelligent_cache import query_cache, component_cache
from medical_rag.utils.logging import logger, log_function_call, log_performance
from medical_rag.utils.error_handling import (
    handle_exceptions, ErrorContext, RetrievalError, GenerationError, SafetyError
)

@dataclass
class OrchestratorResult:
    answer: str
    citations: List[Dict[str, Any]]
    safety: Dict[str, Any]
    debug: Dict[str, Any]


class MedicalRAGOrchestrator:
    def __init__(self):
        # Lazy loading - initialize only basic state
        self._engine: Optional[Any] = None
        self._bm25_ready = False
        self._bm25: Optional[Any] = None
        self._raw_texts: List[str] = []
        self._sources: List[str] = []
        self._cross: Optional[Any] = None
        self._cross_loaded = False
        self._prewarmed = False
    
    def prewarm_components(self):
        """Pre-warm components for faster first query."""
        if self._prewarmed:
            return
        
        print("Pre-warming components for faster responses...")
        start_time = time.time()
        
        # Pre-warm embedding model with dedicated method
        try:
            self.engine.warmup_embedding_model()
        except Exception as e:
            print(f"Warning: Could not pre-warm embedding model: {e}")
        
        # Pre-warm BM25
        self._ensure_bm25()
        
        # Pre-warm cross-encoder if enabled
        self._get_cross_encoder()
        
        self._prewarmed = True
        warmup_time = time.time() - start_time
        print(f"Components pre-warmed in {warmup_time:.3f}s")
    
    @property
    def engine(self):
        """Lazy load the RAG engine only when needed."""
        if self._engine is None:
            from medical_rag.core.rag_engine import RAGEngine
            self._engine = RAGEngine()
        return self._engine
    
    def _get_cross_encoder(self):
        """Lazy load cross encoder with caching."""
        if not self._cross_loaded:
            self._cross_loaded = True
            if settings.enable_cross_encoder == "1":
                try:
                    def load_cross_encoder():
                        from sentence_transformers import CrossEncoder
                        return CrossEncoder(settings.cross_encoder_model, trust_remote_code=True)
                    
                    self._cross = component_cache.get_or_load("cross_encoder", load_cross_encoder)
                except Exception:
                    self._cross = None
        return self._cross

    def _ensure_bm25(self):
        """Ensure BM25 is loaded with component caching."""
        if self._bm25_ready:
            return
        
        proc_path = Path("data/processed/faq.jsonl")
        if not proc_path.exists():
            self._bm25_ready = True
            return
        
        def load_bm25_data():
            """Load BM25 data and create retriever."""
            cache_path = Path(settings.bm25_cache_path)
            texts: List[str] = []
            sources: List[str] = []
            loaded = False
            
            if cache_path.exists():
                try:
                    import pickle
                    with cache_path.open("rb") as cf:
                        data = pickle.load(cf)
                    texts = data.get("texts", [])
                    sources = data.get("sources", [])
                    loaded = True
                except Exception:
                    loaded = False
            
            if not loaded:
                with proc_path.open() as f:
                    for line in f:
                        item = json.loads(line)
                        texts.append(item["text"])
                        sources.append(item.get("source", "unknown"))
                
                # Cache the data
                try:
                    import pickle
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    with cache_path.open("wb") as cf:
                        pickle.dump({"texts": texts, "sources": sources}, cf)
                except Exception:
                    pass  # Cache write failed, but continue
            
            # Create BM25 retriever
            if texts:
                from medical_rag.core.architecture.retrievers import BM25Retriever
                return BM25Retriever(texts), texts, sources
            return None, [], []
        
        # Use component cache for BM25
        cached_result = component_cache.get_or_load("bm25_data", load_bm25_data)
        if cached_result:
            self._bm25, self._raw_texts, self._sources = cached_result
        
        self._bm25_ready = True

    def answer_with_cache(self, query: str, top_k: int = None) -> OrchestratorResult:
        """Generate an answer using intelligent caching for faster responses."""
        # Check cache first
        cached_query = query_cache.find_similar_cached_query(query)
        if cached_query:
            logger.info("Cache hit! Using cached result for similar query.")
            return OrchestratorResult(
                answer=cached_query.result,
                citations=[{"source": "cached", "score": 1.0, "methods": ["cache"]}],
                safety={"level": "low_risk", "flags": [], "red_flags": [], "blocked": False},
                debug={"cache_hit": True, "original_query": cached_query.query}
            )
        
        # Generate fresh answer
        start_time = time.time()
        result = self.answer_parallel(query, top_k)
        processing_time = time.time() - start_time
        
        # Cache the result for future use
        try:
            # Get query embedding for semantic matching
            query_embedding = None
            if hasattr(self.engine, 'embed_model'):
                query_embedding = self.engine.embed_model.get_text_embedding(query)
            
            query_cache.cache_query_result(
                query=query,
                result=result.answer,
                retrieval_results=result.citations,
                query_embedding=query_embedding
            )
            logger.info("Cached query result for future use.")
        except Exception as e:
            print(f"Warning: Could not cache result: {e}")
        
        # Add performance info to debug
        result.debug["processing_time"] = processing_time
        result.debug["cache_hit"] = False
        
        return result

    @handle_exceptions(default_return=None, log_context="orchestrator_answer")
    def answer(self, query: str, top_k: int = None) -> OrchestratorResult:
        """Generate an answer using hybrid retrieval and safety checks."""
        with ErrorContext("answer_generation", query=query, top_k=top_k):
            log_function_call("answer", query=query, top_k=top_k)
            
            top_k = top_k or settings.top_k
            debug_info = {}
            
            # Step 1: Query analysis and expansion (lazy import)
            try:
                from medical_rag.core.architecture.query_classifier import classify_and_expand_dict
                expansion = classify_and_expand_dict(query)
                debug_info["query_expansion"] = expansion
                logger.debug(f"Query expansion completed: {expansion}")
            except Exception as e:
                logger.error(f"Query expansion failed: {e}")
                expansion = {"original": query, "expanded": query}
            
            # Step 2: Safety check (lazy import)
            try:
                from medical_rag.core.architecture.safety import detect_safety, scrub_pii
                safety_risk = detect_safety(query)
                debug_info["safety_check"] = {
                    "level": safety_risk.level,
                    "flags": safety_risk.flags,
                    "red_flags": safety_risk.red_flags,
                    "blocked": safety_risk.blocked
                }
                logger.debug(f"Safety check completed: {safety_risk.level}")
            except Exception as e:
                logger.error(f"Safety check failed: {e}")
                raise SafetyError("Safety validation failed", context={"query": query})
        
        # If high risk, return early with safety message
        if safety_risk.level == "high_risk":
            return OrchestratorResult(
                answer="I cannot provide information on this topic. Please consult a healthcare professional.",
                citations=[],
                safety={
                    "level": safety_risk.level,
                    "flags": safety_risk.flags,
                    "red_flags": safety_risk.red_flags,
                    "blocked": safety_risk.blocked
                },
                debug=debug_info
            )
        
        # Step 3: Dense retrieval via RAG engine
        dense_results = self.engine.retrieve(expansion["expanded_query"], top_k=top_k * 2)
        debug_info["dense_results"] = len(dense_results)
        
        # Step 4: BM25 retrieval
        self._ensure_bm25()
        bm25_results = []
        if self._bm25:
            indices = self._bm25.retrieve(expansion["expanded_query"], k=top_k * 2)
            for i, idx in enumerate(indices):
                # Assign decreasing scores based on rank
                score = 1.0 - (i / len(indices))  # Simple ranking score
                bm25_results.append((idx, score))
        
        debug_info["bm25_results"] = len(bm25_results)
        
        # Step 5: Fuzzy matching for symptom queries
        fuzzy_results = []
        if expansion.get("intent") == "symptoms":
            from medical_rag.core.architecture.retrievers import fuzzy_score
            for i, text in enumerate(self._raw_texts):
                score = fuzzy_score(expansion["expanded_query"], text)
                if score > 0.3:  # threshold
                    fuzzy_results.append((i, score))
            fuzzy_results.sort(key=lambda x: x[1], reverse=True)
            fuzzy_results = fuzzy_results[:top_k]
        
        debug_info["fuzzy_results"] = len(fuzzy_results)
        
        # Step 6: Fusion and deduplication
        combined_items = []
        
        # Add dense results
        for result in dense_results:
            combined_items.append({
                "text": result.text,
                "source": result.metadata.get("source", "unknown"),
                "dense_score": result.score,
                "bm25_score": 0.0,
                "fuzzy_score": 0.0,
                "methods": ["dense"]
            })
        
        # Add BM25 results
        for idx, score in bm25_results:
            # Check if already in combined_items by text similarity
            existing = None
            for item in combined_items:
                if item["text"][:100] == self._raw_texts[idx][:100]:  # rough dedup
                    existing = item
                    break
            
            if existing:
                existing["bm25_score"] = score
                existing["methods"].append("bm25")
            else:
                combined_items.append({
                    "text": self._raw_texts[idx],
                    "source": self._sources[idx] if idx < len(self._sources) else "unknown",
                    "dense_score": 0.0,
                    "bm25_score": score,
                    "fuzzy_score": 0.0,
                    "methods": ["bm25"]
                })
        
        # Add fuzzy results
        for idx, score in fuzzy_results:
            existing = None
            for item in combined_items:
                if item["text"][:100] == self._raw_texts[idx][:100]:
                    existing = item
                    break
            
            if existing:
                existing["fuzzy_score"] = score
                existing["methods"].append("fuzzy")
            else:
                combined_items.append({
                    "text": self._raw_texts[idx],
                    "source": self._sources[idx] if idx < len(self._sources) else "unknown",
                    "dense_score": 0.0,
                    "bm25_score": 0.0,
                    "fuzzy_score": score,
                    "methods": ["fuzzy"]
                })
        
        # Calculate fusion score
        for item in combined_items:
            item["fusion_score"] = (
                item["dense_score"] * settings.fusion_dense_weight +
                item["bm25_score"] * settings.fusion_bm25_weight +
                item["fuzzy_score"] * settings.fusion_fuzzy_weight
            )
        
        # Sort by fusion score
        combined_items.sort(key=lambda x: x["fusion_score"], reverse=True)
        
        # Step 7: Cross-encoder reranking (if enabled)
        cross_encoder = self._get_cross_encoder()
        if cross_encoder and len(combined_items) > 1:
            try:
                pairs = [(query, item["text"]) for item in combined_items[:settings.cross_encoder_max]]
                cross_scores = cross_encoder.predict(pairs)
                for i, score in enumerate(cross_scores):
                    if i < len(combined_items):
                        combined_items[i]["cross_score"] = float(score)
                        combined_items[i]["fusion_score"] = combined_items[i]["fusion_score"] * settings.cross_encoder_weight + float(score)
                
                combined_items.sort(key=lambda x: x["fusion_score"], reverse=True)
                debug_info["cross_encoder_reranked"] = True
            except Exception as e:
                debug_info["cross_encoder_error"] = str(e)
        
        # Take top results
        final_results = combined_items[:top_k]
        debug_info["final_results"] = len(final_results)
        
        # Step 8: Generate context and answer
        context_parts = []
        for i, item in enumerate(final_results):
            context_parts.append(f"[{i+1}] {item['text']}")
        
        context = "\\n\\n".join(context_parts)
        
        # Truncate context if too long
        if len(context) > settings.max_context_tokens * 4:  # rough token estimate
            context = context[:settings.max_context_tokens * 4]
        
        debug_info["context_length"] = len(context)
        
        # Generate answer using the engine's LLM
        prompt = f"""You are a medical information assistant. Based on the provided medical documents, answer the user's question accurately and comprehensively.

Context from medical sources:
{context}

Question: {query}

Instructions:
- Provide a clear, accurate answer based on the context
- If the context doesn't contain enough information, say so
- Include specific symptoms, stages, or recommendations when available
- Always recommend consulting healthcare professionals for personal medical advice

Answer:"""
        
        try:
            response = self.engine.llm.complete(prompt)
            answer = response.text.strip()
        except Exception as e:
            answer = f"Error generating answer: {str(e)}"
        
        # Step 9: Apply safety filtering
        from medical_rag.core.architecture.safety import apply_safety
        answer = apply_safety(answer, safety_risk)
        answer = scrub_pii(answer)
        
        # Prepare citations
        citations = []
        for item in final_results:
            citations.append({
                "source": item["source"],
                "score": item["fusion_score"],
                "methods": item["methods"]
            })
        
        return OrchestratorResult(
            answer=answer,
            citations=citations,
            safety={
                "level": safety_risk.level,
                "flags": safety_risk.flags,
                "red_flags": safety_risk.red_flags,
                "blocked": safety_risk.blocked
            },
            debug=debug_info
        )
    
    def answer_parallel(self, query: str, top_k: int = None) -> OrchestratorResult:
        """Generate an answer using parallel hybrid retrieval."""
        top_k = top_k or settings.top_k
        debug_info = {}
        
        # Step 1: Query analysis and expansion (lazy import)
        from medical_rag.core.architecture.query_classifier import classify_and_expand_dict
        expansion = classify_and_expand_dict(query)
        debug_info["query_expansion"] = expansion
        
        # Step 2: Safety check (lazy import)
        from medical_rag.core.architecture.safety import detect_safety, scrub_pii
        safety_risk = detect_safety(query)
        debug_info["safety_check"] = {
            "level": safety_risk.level,
            "flags": safety_risk.flags,
            "red_flags": safety_risk.red_flags,
            "blocked": safety_risk.blocked
        }
        
        # If high risk, return early with safety message
        if safety_risk.level == "high_risk":
            return OrchestratorResult(
                answer="I cannot provide information on this topic. Please consult a healthcare professional.",
                citations=[],
                safety={
                    "level": safety_risk.level,
                    "flags": safety_risk.flags,
                    "red_flags": safety_risk.red_flags,
                    "blocked": safety_risk.blocked
                },
                debug=debug_info
            )
        
        # Step 3: Parallel hybrid retrieval
        from medical_rag.core.parallel_retrieval import ParallelRetriever
        parallel_retriever = ParallelRetriever(self)
        
        retrieval_results = parallel_retriever.parallel_hybrid_retrieval(
            expansion["expanded_query"], top_k, expansion.get("intent", "general")
        )
        
        debug_info.update({
            "parallel_retrieval_time": retrieval_results["retrieval_time"],
            "dense_results": retrieval_results["dense_count"],
            "bm25_results": retrieval_results["bm25_count"],
            "fuzzy_results": retrieval_results["fuzzy_count"]
        })
        
        # Process results and generate answer
        dense_results = retrieval_results["dense_results"]
        bm25_results = retrieval_results["bm25_results"]
        
        # Simple fusion for parallel results
        combined_items = []
        
        # Add dense results
        for result in dense_results:
            combined_items.append({
                "text": result.text,
                "source": result.metadata.get("source", "unknown"),
                "score": result.score,
                "methods": ["dense"]
            })
        
        # Add top BM25 results (simplified)
        for i, (idx, _) in enumerate(bm25_results[:top_k]):
            if idx < len(self._raw_texts):
                score = 1.0 - (i / len(bm25_results)) if bm25_results else 0
                combined_items.append({
                    "text": self._raw_texts[idx],
                    "source": self._sources[idx] if idx < len(self._sources) else "unknown",
                    "score": score,
                    "methods": ["bm25"]
                })
        
        # Sort and take top results
        combined_items.sort(key=lambda x: x["score"], reverse=True)
        final_results = combined_items[:top_k]
        
        # Generate context
        context_parts = [f"[{i+1}] {item['text']}" for i, item in enumerate(final_results)]
        context = "\\n\\n".join(context_parts)
        
        if len(context) > settings.max_context_tokens * 4:
            context = context[:settings.max_context_tokens * 4]
        
        debug_info["context_length"] = len(context)
        
        # Generate answer
        prompt = f"""You are a medical information assistant. Based on the provided medical documents, answer the user's question accurately and comprehensively.

Context from medical sources:
{context}

Question: {query}

Instructions:
- Provide a clear, accurate answer based on the context
- If the context doesn't contain enough information, say so
- Include specific symptoms, stages, or recommendations when available
- Always recommend consulting healthcare professionals for personal medical advice

Answer:"""
        
        try:
            response = self.engine.llm.complete(prompt)
            answer = response.text.strip()
        except Exception as e:
            answer = f"Error generating answer: {str(e)}"
        
        # Apply safety filtering
        from medical_rag.core.architecture.safety import apply_safety
        answer = apply_safety(answer, safety_risk)
        answer = scrub_pii(answer)
        
        # Prepare citations
        citations = []
        for item in final_results:
            citations.append({
                "source": item["source"],
                "score": item["score"],
                "methods": item["methods"]
            })
        
        return OrchestratorResult(
            answer=answer,
            citations=citations,
            safety={
                "level": safety_risk.level,
                "flags": safety_risk.flags,
                "red_flags": safety_risk.red_flags,
                "blocked": safety_risk.blocked
            },
            debug=debug_info
        )