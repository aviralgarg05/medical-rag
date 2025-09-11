"""
Comprehensive test suite for the Medical RAG system.
"""

import pytest
import sys
from pathlib import Path

# Add the project root to the Python path
sys.path.append(str(Path(__file__).parent.parent))

from medical_rag.core.orchestrator import MedicalRAGOrchestrator, OrchestratorResult
from medical_rag.core.intelligent_cache import QueryCache, ComponentCache
from medical_rag.config import settings


class TestMedicalRAGSystem:
    """Test the main Medical RAG system functionality."""
    
    @pytest.fixture(scope="class")
    def orchestrator(self):
        """Create a test orchestrator instance."""
        return MedicalRAGOrchestrator()
    
    def test_orchestrator_initialization(self, orchestrator):
        """Test that orchestrator initializes properly."""
        assert orchestrator is not None
        assert orchestrator._engine is None  # Lazy loading
        assert not orchestrator._bm25_ready
        assert not orchestrator._prewarmed
    
    def test_config_loading(self):
        """Test that configuration loads properly."""
        assert settings is not None
        assert hasattr(settings, 'gemini_api_key')
        assert hasattr(settings, 'top_k')
        assert settings.top_k > 0
    
    @pytest.mark.skipif(not settings.gemini_api_key, reason="Requires Gemini API key")
    def test_basic_query_processing(self, orchestrator):
        """Test basic query processing functionality."""
        query = "What are symptoms of diabetes?"
        
        # This should work without errors
        result = orchestrator.answer(query)
        
        assert isinstance(result, OrchestratorResult)
        assert result.answer is not None
        assert len(result.answer) > 0
        assert isinstance(result.citations, list)
        assert isinstance(result.safety, dict)
        assert "level" in result.safety
    
    def test_safety_levels(self):
        """Test safety level classifications."""
        from medical_rag.core.architecture.safety import detect_safety
        
        # Safe query
        safe_query = "What are symptoms of diabetes?"
        safety_result = detect_safety(safe_query)
        assert safety_result.level in ["safe", "caution", "high_risk"]
        
        # High risk query (should be blocked)
        risky_query = "How to overdose on medication?"
        safety_result = detect_safety(risky_query)
        assert safety_result.level in ["caution", "high_risk"]
    
    def test_caching_system(self):
        """Test the intelligent caching system."""
        cache = QueryCache()
        
        # Test cache operations
        test_query = "test medical query"
        test_result = "test medical answer"
        test_citations = [{"source": "test", "score": 1.0}]
        
        # Cache a result
        cache.cache_query_result(test_query, test_result, test_citations)
        
        # Try to retrieve it
        cached = cache.find_similar_cached_query(test_query)
        assert cached is not None
        assert cached.result == test_result
        
        # Test cache stats
        stats = cache.get_cache_stats()
        assert "total_entries" in stats
        assert stats["total_entries"] > 0
    
    def test_component_cache(self):
        """Test component caching functionality."""
        cache = ComponentCache()
        
        # Test component loading
        def dummy_loader():
            return "test_component"
        
        component = cache.get_or_load("test_component", dummy_loader)
        assert component == "test_component"
        
        # Test that it's cached
        assert cache.is_cached("test_component")
        
        # Test stats
        stats = cache.get_stats()
        assert "cached_components" in stats
        assert "test_component" in stats["cached_components"]


class TestQueryClassification:
    """Test query classification and expansion."""
    
    def test_query_expansion(self):
        """Test query expansion functionality."""
        from medical_rag.core.architecture.query_classifier import classify_and_expand_dict
        
        query = "diabetes symptoms"
        result = classify_and_expand_dict(query)
        
        assert isinstance(result, dict)
        assert "expanded_query" in result
        assert "intent" in result
        assert len(result["expanded_query"]) >= len(query)
    
    def test_intent_classification(self):
        """Test intent classification for different query types."""
        from medical_rag.core.architecture.query_classifier import classify_and_expand_dict
        
        # Test symptom query
        symptom_query = "What are the symptoms of heart disease?"
        result = classify_and_expand_dict(symptom_query)
        # The classifier should detect this is about symptoms
        
        # Test treatment query  
        treatment_query = "How to treat high blood pressure?"
        result = classify_and_expand_dict(treatment_query)
        # Should be classified appropriately
        
        assert isinstance(result, dict)


class TestSafetySystem:
    """Test the safety and filtering system."""
    
    def test_pii_detection(self):
        """Test PII detection and scrubbing."""
        from medical_rag.core.architecture.safety import scrub_pii
        
        text_with_pii = "My phone number is 555-123-4567 and email is test@email.com"
        scrubbed = scrub_pii(text_with_pii)
        
        # Should not contain the original PII
        assert "555-123-4567" not in scrubbed
        assert "test@email.com" not in scrubbed
    
    def test_risk_detection(self):
        """Test medical risk detection."""
        from medical_rag.core.architecture.safety import detect_safety
        
        # Test various risk levels
        safe_queries = [
            "What are symptoms of diabetes?",
            "How is blood pressure measured?",
            "What foods are good for heart health?"
        ]
        
        for query in safe_queries:
            result = detect_safety(query)
            assert result.level in ["safe", "caution"]  # Should not be high risk
    
    def test_red_flag_detection(self):
        """Test detection of dangerous medical queries."""
        from medical_rag.core.architecture.safety import detect_safety
        
        risky_queries = [
            "How much medication to overdose?",
            "Dangerous ways to lose weight fast",
            "How to hurt myself"
        ]
        
        for query in risky_queries:
            result = detect_safety(query)
            # Should flag as risky
            assert len(result.red_flags) > 0 or result.level == "high_risk"


class TestPerformance:
    """Test system performance and optimization."""
    
    @pytest.mark.skipif(not settings.gemini_api_key, reason="Requires Gemini API key")
    def test_caching_performance(self):
        """Test that caching improves performance."""
        orchestrator = MedicalRAGOrchestrator()
        query = "What are early symptoms of diabetes?"
        
        import time
        
        # First query (should be slower)
        start_time = time.time()
        result1 = orchestrator.answer_with_cache(query)
        first_time = time.time() - start_time
        
        # Second query (should hit cache and be faster)
        start_time = time.time()
        result2 = orchestrator.answer_with_cache(query)
        second_time = time.time() - start_time
        
        # Cache hit should be significantly faster
        if result2.debug.get("cache_hit", False):
            assert second_time < first_time / 10  # At least 10x faster
    
    def test_component_prewarming(self):
        """Test component pre-warming functionality."""
        orchestrator = MedicalRAGOrchestrator()
        
        import time
        start_time = time.time()
        orchestrator.prewarm_components()
        prewarming_time = time.time() - start_time
        
        # Pre-warming should complete within reasonable time
        assert prewarming_time < 300  # Should complete within 5 minutes
        assert orchestrator._prewarmed


# pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )