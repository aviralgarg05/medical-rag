"""Parallel processing utilities for faster hybrid retrieval."""
import asyncio
import concurrent.futures
from typing import List, Dict, Any, Tuple, Optional
import time


class ParallelRetriever:
    """Manages parallel execution of hybrid retrieval methods."""
    
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
    
    def run_dense_retrieval(self, query: str, top_k: int) -> List[Any]:
        """Run dense retrieval."""
        try:
            return self.orchestrator.engine.retrieve(query, top_k=top_k * 2)
        except Exception as e:
            print(f"Dense retrieval error: {e}")
            return []
    
    def run_bm25_retrieval(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        """Run BM25 retrieval."""
        try:
            self.orchestrator._ensure_bm25()
            if self.orchestrator._bm25:
                indices = self.orchestrator._bm25.retrieve(query, k=top_k * 2)
                return [(i, idx) for i, idx in enumerate(indices)]
            return []
        except Exception as e:
            print(f"BM25 retrieval error: {e}")
            return []
    
    def run_fuzzy_retrieval(self, query: str, top_k: int, intent: str) -> List[Tuple[int, float]]:
        """Run fuzzy retrieval for symptom queries."""
        try:
            if intent != "symptoms":
                return []
            
            from src.architecture.retrievers import fuzzy_score
            fuzzy_results = []
            for i, text in enumerate(self.orchestrator._raw_texts):
                score = fuzzy_score(query, text)
                if score > 0.3:  # threshold
                    fuzzy_results.append((i, score))
            
            fuzzy_results.sort(key=lambda x: x[1], reverse=True)
            return fuzzy_results[:top_k]
        except Exception as e:
            print(f"Fuzzy retrieval error: {e}")
            return []
    
    def parallel_hybrid_retrieval(self, query: str, top_k: int, intent: str = "general") -> Dict[str, Any]:
        """Run all retrieval methods in parallel."""
        start_time = time.time()
        
        # Use ThreadPoolExecutor for I/O-bound operations
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            # Submit all retrieval tasks
            dense_future = executor.submit(self.run_dense_retrieval, query, top_k)
            bm25_future = executor.submit(self.run_bm25_retrieval, query, top_k)
            fuzzy_future = executor.submit(self.run_fuzzy_retrieval, query, top_k, intent)
            
            # Collect results as they complete
            dense_results = dense_future.result()
            bm25_results = bm25_future.result()
            fuzzy_results = fuzzy_future.result()
        
        retrieval_time = time.time() - start_time
        
        return {
            "dense_results": dense_results,
            "bm25_results": bm25_results,
            "fuzzy_results": fuzzy_results,
            "retrieval_time": retrieval_time,
            "dense_count": len(dense_results),
            "bm25_count": len(bm25_results),
            "fuzzy_count": len(fuzzy_results)
        }