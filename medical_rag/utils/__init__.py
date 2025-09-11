"""
Utility modules for the Medical RAG system.

Contains logging, error handling, and data processing utilities
for the medical knowledge base system.
"""

from .logging import MedicalRAGLogger, logger, log_function_call, log_performance, log_error
from .error_handling import (
    MedicalRAGError, ConfigurationError, DataProcessingError, RetrievalError,
    GenerationError, CacheError, SafetyError, handle_exceptions, safe_execute,
    validate_required_params, retry_on_failure, ErrorContext, create_error_response
)
from .faq_datasets import ensure_dirs, try_load_hf_medquad, save_processed

__all__ = [
    "MedicalRAGLogger", "logger",
    "log_function_call", "log_performance", "log_error",
    "MedicalRAGError", "ConfigurationError", "DataProcessingError", "RetrievalError",
    "GenerationError", "CacheError", "SafetyError", "handle_exceptions", "safe_execute",
    "validate_required_params", "retry_on_failure", "ErrorContext", "create_error_response",
    "ensure_dirs", "try_load_hf_medquad", "save_processed"
]

__all__ = [
    "ensure_dirs",
    "try_load_hf_medquad", 
    "save_processed",
    "download_and_process_web_dataset",
    "ingest_documents"
]