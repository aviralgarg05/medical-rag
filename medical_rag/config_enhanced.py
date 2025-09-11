"""
Configuration module for the Medical RAG system.
Enhanced with logging and error handling.
"""

import os
from pathlib import Path
from typing import Dict, Any

from medical_rag.utils.logging import logger
from medical_rag.utils.error_handling import ConfigurationError, validate_required_params

class Settings:
    """Configuration settings for the Medical RAG system."""
    
    def __init__(self):
        """Initialize settings with validation."""
        self._load_settings()
        self._validate_settings()
    
    def _load_settings(self):
        """Load configuration settings."""
        try:
            # API Configuration
            self.gemini_api_key = os.getenv('GEMINI_API_KEY')
            
            # Model Configuration
            self.gemini_model = os.getenv('GEMINI_MODEL', 'gemini-1.5-flash')
            self.embedding_model = 'sentence-transformers/all-MiniLM-L6-v2'
            
            # Generation Settings
            self.temperature = float(os.getenv('TEMPERATURE', '0.1'))
            self.max_tokens = int(os.getenv('MAX_TOKENS', '2048'))
            self.top_k = int(os.getenv('TOP_K', '5'))
            
            # Data Paths
            self.data_dir = Path(os.getenv('DATA_DIR', 'data'))
            self.vectorstore_dir = Path(os.getenv('VECTORSTORE_DIR', 'vectorstore'))
            self.cache_dir = self.data_dir / 'cache'
            
            # Performance Settings
            self.enable_caching = os.getenv('ENABLE_CACHING', 'true').lower() == 'true'
            self.cache_ttl = int(os.getenv('CACHE_TTL', '3600'))  # 1 hour
            self.parallel_retrieval = os.getenv('PARALLEL_RETRIEVAL', 'true').lower() == 'true'
            
            # Safety Settings
            self.safety_level = os.getenv('SAFETY_LEVEL', 'medium')
            self.enable_safety_checks = os.getenv('ENABLE_SAFETY_CHECKS', 'true').lower() == 'true'
            
            # Logging Settings
            self.log_level = os.getenv('LOG_LEVEL', 'INFO')
            self.enable_debug = os.getenv('ENABLE_DEBUG', 'false').lower() == 'true'
            
            logger.info("Configuration loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise ConfigurationError(f"Configuration loading failed: {e}")
    
    def _validate_settings(self):
        """Validate required settings."""
        try:
            # Validate required parameters
            validate_required_params(gemini_api_key=self.gemini_api_key)
            
            # Validate numeric ranges
            if not 0 <= self.temperature <= 2:
                raise ConfigurationError("Temperature must be between 0 and 2")
            
            if self.max_tokens <= 0:
                raise ConfigurationError("Max tokens must be positive")
            
            if self.top_k <= 0:
                raise ConfigurationError("Top K must be positive")
            
            # Validate safety level
            valid_safety_levels = ['low', 'medium', 'high']
            if self.safety_level not in valid_safety_levels:
                raise ConfigurationError(
                    f"Safety level must be one of {valid_safety_levels}, got {self.safety_level}"
                )
            
            # Create directories
            self.data_dir.mkdir(exist_ok=True)
            self.cache_dir.mkdir(exist_ok=True)
            self.vectorstore_dir.mkdir(exist_ok=True)
            
            logger.info("Configuration validation completed")
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            raise ConfigurationError(f"Configuration validation failed: {e}")
    
    def get_config_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary."""
        return {
            'gemini_model': self.gemini_model,
            'embedding_model': self.embedding_model,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'top_k': self.top_k,
            'safety_level': self.safety_level,
            'enable_caching': self.enable_caching,
            'parallel_retrieval': self.parallel_retrieval,
            'data_dir': str(self.data_dir),
            'vectorstore_dir': str(self.vectorstore_dir),
            'cache_dir': str(self.cache_dir)
        }
    
    def update_setting(self, key: str, value: Any):
        """Update a configuration setting."""
        if hasattr(self, key):
            old_value = getattr(self, key)
            setattr(self, key, value)
            logger.info(f"Updated setting {key}: {old_value} -> {value}")
        else:
            logger.warning(f"Unknown setting: {key}")


# Global settings instance
settings = Settings()