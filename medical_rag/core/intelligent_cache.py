"""Smart caching system for query results and component caching."""
import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from dataclasses import dataclass


@dataclass
class CachedQuery:
    """Represents a cached query with metadata."""
    query: str
    query_hash: str
    result: str
    retrieval_results: List[Dict[str, Any]]
    timestamp: float
    embedding: Optional[np.ndarray] = None
    similarity_threshold: float = 0.95


class QueryCache:
    """Intelligent query caching with semantic similarity matching."""
    
    def __init__(self, cache_dir: str = "data/cache", ttl_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.ttl_seconds = ttl_hours * 3600
        self.query_cache_file = self.cache_dir / "query_cache.pkl"
        self.similarity_threshold = 0.95
        
        # Load existing cache
        self._cache: Dict[str, CachedQuery] = self._load_cache()
        
    def _load_cache(self) -> Dict[str, CachedQuery]:
        """Load existing cache from disk."""
        if self.query_cache_file.exists():
            try:
                with open(self.query_cache_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"Warning: Could not load query cache: {e}")
        return {}
    
    def _save_cache(self):
        """Save cache to disk."""
        try:
            with open(self.query_cache_file, 'wb') as f:
                pickle.dump(self._cache, f)
        except Exception as e:
            print(f"Warning: Could not save query cache: {e}")
    
    def _compute_query_hash(self, query: str) -> str:
        """Compute deterministic hash for query."""
        return hashlib.md5(query.lower().strip().encode()).hexdigest()
    
    def _is_expired(self, cached_query: CachedQuery) -> bool:
        """Check if cached query has expired."""
        return time.time() - cached_query.timestamp > self.ttl_seconds
    
    def _compute_similarity(self, query1_embedding: np.ndarray, query2_embedding: np.ndarray) -> float:
        """Compute cosine similarity between query embeddings."""
        if query1_embedding is None or query2_embedding is None:
            return 0.0
        
        # Normalize vectors
        norm1 = np.linalg.norm(query1_embedding)
        norm2 = np.linalg.norm(query2_embedding)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        return np.dot(query1_embedding, query2_embedding) / (norm1 * norm2)
    
    def find_similar_cached_query(self, query: str, query_embedding: Optional[np.ndarray] = None) -> Optional[CachedQuery]:
        """Find semantically similar cached query."""
        query_hash = self._compute_query_hash(query)
        
        # Exact match first
        if query_hash in self._cache:
            cached = self._cache[query_hash]
            if not self._is_expired(cached):
                return cached
            else:
                # Remove expired cache
                del self._cache[query_hash]
        
        # Semantic similarity match if embedding provided
        if query_embedding is not None:
            best_match = None
            best_similarity = 0.0
            
            for cached_query in self._cache.values():
                if self._is_expired(cached_query):
                    continue
                    
                if cached_query.embedding is not None:
                    similarity = self._compute_similarity(query_embedding, cached_query.embedding)
                    if similarity > best_similarity and similarity >= self.similarity_threshold:
                        best_similarity = similarity
                        best_match = cached_query
            
            return best_match
        
        return None
    
    def cache_query_result(self, query: str, result: str, retrieval_results: List[Dict[str, Any]], 
                          query_embedding: Optional[np.ndarray] = None):
        """Cache query result with metadata."""
        query_hash = self._compute_query_hash(query)
        
        cached_query = CachedQuery(
            query=query,
            query_hash=query_hash,
            result=result,
            retrieval_results=retrieval_results,
            timestamp=time.time(),
            embedding=query_embedding
        )
        
        self._cache[query_hash] = cached_query
        self._save_cache()
    
    def clear_expired(self):
        """Remove expired cache entries."""
        expired_keys = [
            key for key, cached_query in self._cache.items()
            if self._is_expired(cached_query)
        ]
        
        for key in expired_keys:
            del self._cache[key]
        
        if expired_keys:
            self._save_cache()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_entries = len(self._cache)
        expired_entries = sum(1 for cached in self._cache.values() if self._is_expired(cached))
        
        return {
            "total_entries": total_entries,
            "active_entries": total_entries - expired_entries,
            "expired_entries": expired_entries,
            "cache_file": str(self.query_cache_file),
            "ttl_hours": self.ttl_seconds / 3600
        }


class ComponentCache:
    """Cache for expensive ML components."""
    
    def __init__(self):
        self._components = {}
        self._load_times = {}
    
    def get_or_load(self, component_name: str, loader_func, force_reload: bool = False):
        """Get component from cache or load if not cached."""
        if component_name not in self._components or force_reload:
            print(f"Loading {component_name}...")
            start_time = time.time()
            self._components[component_name] = loader_func()
            load_time = time.time() - start_time
            self._load_times[component_name] = load_time
            print(f"{component_name} loaded in {load_time:.3f}s")
        
        return self._components[component_name]
    
    def is_cached(self, component_name: str) -> bool:
        """Check if component is cached."""
        return component_name in self._components
    
    def clear_component(self, component_name: str):
        """Remove component from cache."""
        if component_name in self._components:
            del self._components[component_name]
        if component_name in self._load_times:
            del self._load_times[component_name]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "cached_components": list(self._components.keys()),
            "load_times": self._load_times.copy(),
            "total_components": len(self._components)
        }


# Global instances
query_cache = QueryCache()
component_cache = ComponentCache()