"""
Professional error handling utilities for the Medical RAG system.
"""

import traceback
from typing import Any, Dict, Optional, Type, Union
from functools import wraps

from .logging import log_error, logger


class MedicalRAGError(Exception):
    """Base exception class for Medical RAG system."""
    
    def __init__(self, message: str, context: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.context = context or {}
    
    def __str__(self):
        if self.context:
            return f"{self.message} | Context: {self.context}"
        return self.message


class ConfigurationError(MedicalRAGError):
    """Raised when there's a configuration issue."""
    pass


class DataProcessingError(MedicalRAGError):
    """Raised when data processing fails."""
    pass


class RetrievalError(MedicalRAGError):
    """Raised when retrieval operations fail."""
    pass


class GenerationError(MedicalRAGError):
    """Raised when LLM generation fails."""
    pass


class CacheError(MedicalRAGError):
    """Raised when caching operations fail."""
    pass


class SafetyError(MedicalRAGError):
    """Raised when safety checks fail."""
    pass


def handle_exceptions(
    exceptions: Union[Type[Exception], tuple] = Exception,
    default_return: Any = None,
    log_context: str = None,
    reraise: bool = False
):
    """Decorator for handling exceptions in functions."""
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except exceptions as e:
                context = log_context or func.__name__
                log_error(e, context)
                
                if reraise:
                    raise
                
                return default_return
        return wrapper
    return decorator


def safe_execute(
    func,
    *args,
    default_return=None,
    log_context: str = None,
    **kwargs
):
    """Safely execute a function with error handling."""
    try:
        return func(*args, **kwargs)
    except Exception as e:
        context = log_context or func.__name__
        log_error(e, context)
        return default_return


def validate_required_params(**params):
    """Validate that required parameters are provided."""
    missing = [key for key, value in params.items() if value is None]
    if missing:
        raise ConfigurationError(
            f"Missing required parameters: {missing}",
            context={"missing_params": missing}
        )


def retry_on_failure(
    max_retries: int = 3,
    exceptions: Union[Type[Exception], tuple] = Exception,
    delay: float = 1.0
):
    """Decorator to retry function on failure."""
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        logger.warning(
                            f"Attempt {attempt + 1} failed for {func.__name__}: {e}. "
                            f"Retrying in {delay}s..."
                        )
                        import time
                        time.sleep(delay)
                    else:
                        logger.error(
                            f"All {max_retries + 1} attempts failed for {func.__name__}"
                        )
            
            raise last_exception
        return wrapper
    return decorator


class ErrorContext:
    """Context manager for error handling with additional context."""
    
    def __init__(self, context: str, **kwargs):
        self.context = context
        self.additional_context = kwargs
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            full_context = {
                "operation": self.context,
                **self.additional_context
            }
            
            if isinstance(exc_val, MedicalRAGError):
                exc_val.context.update(full_context)
            else:
                log_error(exc_val, self.context)
        
        return False  # Don't suppress exceptions


def create_error_response(error: Exception, include_traceback: bool = False) -> Dict[str, Any]:
    """Create standardized error response."""
    response = {
        "error": True,
        "error_type": type(error).__name__,
        "message": str(error),
        "timestamp": logger.logger.handlers[0].formatter.formatTime(
            logger.logger.makeRecord(
                "medical_rag", 20, "", 0, "", (), None
            )
        )
    }
    
    if include_traceback:
        response["traceback"] = traceback.format_exc()
    
    if isinstance(error, MedicalRAGError) and error.context:
        response["context"] = error.context
    
    return response