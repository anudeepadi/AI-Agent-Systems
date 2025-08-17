"""
Base Provider - Abstract base class for LLM provider integrations.

This module defines the interface and common functionality for all LLM providers,
ensuring consistent behavior across different AI model services.
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, AsyncGenerator, Union
from enum import Enum

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Types of AI models."""
    TEXT_GENERATION = "text_generation"
    CHAT = "chat"
    EMBEDDING = "embedding"
    IMAGE_GENERATION = "image_generation"
    MULTIMODAL = "multimodal"


class ResponseFormat(Enum):
    """Response format options."""
    TEXT = "text"
    JSON = "json"
    STRUCTURED = "structured"


@dataclass
class ModelInfo:
    """Information about a model."""
    name: str
    provider: str
    model_type: ModelType
    max_context_length: int
    input_cost_per_1k_tokens: float
    output_cost_per_1k_tokens: float
    supports_streaming: bool = True
    supports_functions: bool = False
    supports_vision: bool = False
    description: str = ""
    version: str = "1.0"


@dataclass
class TokenUsage:
    """Token usage statistics."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0


@dataclass
class LLMRequest:
    """Standardized LLM request structure."""
    prompt: str = ""
    messages: List[Dict[str, str]] = field(default_factory=list)
    model: str = ""
    max_tokens: Optional[int] = None
    temperature: float = 0.7
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop_sequences: List[str] = field(default_factory=list)
    stream: bool = False
    response_format: ResponseFormat = ResponseFormat.TEXT
    functions: List[Dict[str, Any]] = field(default_factory=list)
    function_call: Optional[str] = None
    system_message: str = ""
    user_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """Standardized LLM response structure."""
    content: str = ""
    finish_reason: str = "stop"
    model: str = ""
    provider: str = ""
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    response_time: float = 0.0
    cached: bool = False
    function_call: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    request_id: str = ""
    timestamp: float = field(default_factory=time.time)


@dataclass
class StreamChunk:
    """Streaming response chunk."""
    content: str
    finish_reason: Optional[str] = None
    delta_tokens: int = 0
    is_final: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderConfig:
    """Configuration for LLM provider."""
    api_key: str = ""
    api_base: str = ""
    api_version: str = ""
    organization: str = ""
    timeout: float = 60.0
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_requests_per_minute: int = 60
    rate_limit_tokens_per_minute: int = 90000
    enable_caching: bool = True
    cache_ttl: int = 3600
    custom_headers: Dict[str, str] = field(default_factory=dict)
    proxy_url: Optional[str] = None


class BaseLLMProvider(ABC):
    """
    Abstract base class for all LLM providers.
    
    This class defines the interface that all provider implementations must follow
    and provides common functionality for rate limiting, caching, and error handling.
    """
    
    def __init__(self, config: ProviderConfig):
        """
        Initialize the provider.
        
        Args:
            config: Provider configuration
        """
        self.config = config
        self.provider_name = self.__class__.__name__.replace("Provider", "").lower()
        self._rate_limiter = RateLimiter(
            requests_per_minute=config.rate_limit_requests_per_minute,
            tokens_per_minute=config.rate_limit_tokens_per_minute
        )
        self._cache: Dict[str, Any] = {}
        self._request_count = 0
        self._total_tokens = 0
        
    @abstractmethod
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Generate a response to the given request.
        
        Args:
            request: The LLM request
            
        Returns:
            LLM response
        """
        pass
        
    @abstractmethod
    async def stream_generate(self, request: LLMRequest) -> AsyncGenerator[StreamChunk, None]:
        """
        Generate a streaming response to the given request.
        
        Args:
            request: The LLM request
            
        Yields:
            Stream chunks
        """
        pass
        
    @abstractmethod
    def get_available_models(self) -> List[ModelInfo]:
        """
        Get list of available models.
        
        Returns:
            List of model information
        """
        pass
        
    @abstractmethod
    async def validate_config(self) -> bool:
        """
        Validate the provider configuration.
        
        Returns:
            True if configuration is valid
        """
        pass
        
    async def generate_with_fallback(
        self,
        request: LLMRequest,
        fallback_models: Optional[List[str]] = None
    ) -> LLMResponse:
        """
        Generate response with automatic fallback to alternative models.
        
        Args:
            request: The LLM request
            fallback_models: Alternative models to try if primary fails
            
        Returns:
            LLM response
        """
        primary_model = request.model
        models_to_try = [primary_model]
        
        if fallback_models:
            models_to_try.extend(fallback_models)
            
        last_error = None
        
        for model in models_to_try:
            try:
                request.model = model
                return await self.generate(request)
                
            except Exception as e:
                logger.warning(f"Model {model} failed: {e}")
                last_error = e
                continue
                
        # If all models failed, raise the last error
        if last_error:
            raise last_error
        else:
            raise RuntimeError("All fallback models failed")
            
    async def batch_generate(
        self,
        requests: List[LLMRequest],
        max_concurrent: int = 5
    ) -> List[LLMResponse]:
        """
        Generate responses for multiple requests concurrently.
        
        Args:
            requests: List of LLM requests
            max_concurrent: Maximum concurrent requests
            
        Returns:
            List of responses
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_request(request: LLMRequest) -> LLMResponse:
            async with semaphore:
                return await self.generate(request)
                
        tasks = [process_request(request) for request in requests]
        return await asyncio.gather(*tasks, return_exceptions=False)
        
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated token count
        """
        # Simple estimation: ~4 characters per token
        return max(1, len(text) // 4)
        
    def estimate_cost(self, request: LLMRequest, response: LLMResponse) -> float:
        """
        Estimate cost for a request/response pair.
        
        Args:
            request: The request
            response: The response
            
        Returns:
            Estimated cost in USD
        """
        model_info = self.get_model_info(response.model)
        
        if not model_info:
            return 0.0
            
        input_cost = (response.token_usage.prompt_tokens / 1000) * model_info.input_cost_per_1k_tokens
        output_cost = (response.token_usage.completion_tokens / 1000) * model_info.output_cost_per_1k_tokens
        
        return input_cost + output_cost
        
    def get_model_info(self, model_name: str) -> Optional[ModelInfo]:
        """
        Get information about a specific model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Model information if available
        """
        available_models = self.get_available_models()
        
        for model in available_models:
            if model.name == model_name:
                return model
                
        return None
        
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check of the provider.
        
        Returns:
            Health status information
        """
        try:
            # Try a simple request
            test_request = LLMRequest(
                prompt="Hello",
                model=self.get_available_models()[0].name if self.get_available_models() else "default",
                max_tokens=5
            )
            
            start_time = time.time()
            response = await self.generate(test_request)
            response_time = time.time() - start_time
            
            return {
                "healthy": True,
                "provider": self.provider_name,
                "response_time": response_time,
                "request_count": self._request_count,
                "total_tokens": self._total_tokens,
                "rate_limit_status": self._rate_limiter.get_status()
            }
            
        except Exception as e:
            return {
                "healthy": False,
                "provider": self.provider_name,
                "error": str(e),
                "request_count": self._request_count,
                "total_tokens": self._total_tokens
            }
            
    def get_cache_key(self, request: LLMRequest) -> str:
        """
        Generate cache key for request.
        
        Args:
            request: LLM request
            
        Returns:
            Cache key string
        """
        import hashlib
        
        # Create a hash of the relevant request parameters
        cache_data = {
            "prompt": request.prompt,
            "messages": request.messages,
            "model": request.model,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "system_message": request.system_message
        }
        
        cache_str = str(sorted(cache_data.items()))
        return hashlib.md5(cache_str.encode()).hexdigest()
        
    async def _get_cached_response(self, cache_key: str) -> Optional[LLMResponse]:
        """Get cached response if available and not expired."""
        if not self.config.enable_caching:
            return None
            
        if cache_key in self._cache:
            cached_item = self._cache[cache_key]
            
            # Check if expired
            if time.time() - cached_item["timestamp"] < self.config.cache_ttl:
                response = cached_item["response"]
                response.cached = True
                return response
            else:
                # Remove expired item
                del self._cache[cache_key]
                
        return None
        
    def _cache_response(self, cache_key: str, response: LLMResponse) -> None:
        """Cache response."""
        if not self.config.enable_caching:
            return
            
        self._cache[cache_key] = {
            "response": response,
            "timestamp": time.time()
        }
        
        # Simple cache size management
        if len(self._cache) > 1000:
            # Remove oldest entries
            oldest_keys = sorted(
                self._cache.keys(),
                key=lambda k: self._cache[k]["timestamp"]
            )[:100]
            
            for key in oldest_keys:
                del self._cache[key]
                
    async def _apply_rate_limiting(self, estimated_tokens: int) -> None:
        """Apply rate limiting before making request."""
        await self._rate_limiter.acquire(tokens=estimated_tokens)
        
    def _update_usage_stats(self, response: LLMResponse) -> None:
        """Update usage statistics."""
        self._request_count += 1
        self._total_tokens += response.token_usage.total_tokens
        
    async def _retry_with_backoff(
        self,
        func,
        max_retries: Optional[int] = None,
        base_delay: Optional[float] = None
    ):
        """
        Retry function with exponential backoff.
        
        Args:
            func: Function to retry
            max_retries: Maximum number of retries
            base_delay: Base delay between retries
            
        Returns:
            Function result
        """
        max_retries = max_retries or self.config.max_retries
        base_delay = base_delay or self.config.retry_delay
        
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return await func()
                
            except Exception as e:
                last_exception = e
                
                if attempt < max_retries:
                    delay = base_delay * (2 ** attempt)  # Exponential backoff
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s")
                    await asyncio.sleep(delay)
                else:
                    logger.error(f"All {max_retries + 1} attempts failed")
                    
        if last_exception:
            raise last_exception


class RateLimiter:
    """Simple rate limiter for API requests."""
    
    def __init__(self, requests_per_minute: int, tokens_per_minute: int):
        """
        Initialize rate limiter.
        
        Args:
            requests_per_minute: Maximum requests per minute
            tokens_per_minute: Maximum tokens per minute
        """
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        
        self.request_timestamps = []
        self.token_usage = []
        
    async def acquire(self, tokens: int = 1) -> None:
        """
        Acquire permission to make a request.
        
        Args:
            tokens: Number of tokens for this request
        """
        current_time = time.time()
        
        # Clean old timestamps (older than 1 minute)
        cutoff_time = current_time - 60
        self.request_timestamps = [t for t in self.request_timestamps if t > cutoff_time]
        self.token_usage = [(t, tokens) for t, tokens in self.token_usage if t > cutoff_time]
        
        # Check request rate limit
        if len(self.request_timestamps) >= self.requests_per_minute:
            wait_time = 60 - (current_time - self.request_timestamps[0])
            if wait_time > 0:
                logger.info(f"Rate limit hit, waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time)
                
        # Check token rate limit
        total_tokens = sum(token_count for _, token_count in self.token_usage)
        if total_tokens + tokens > self.tokens_per_minute:
            # Wait until we can fit the tokens
            wait_time = 60 - (current_time - self.token_usage[0][0]) if self.token_usage else 0
            if wait_time > 0:
                logger.info(f"Token rate limit hit, waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time)
                
        # Record this request
        self.request_timestamps.append(current_time)
        self.token_usage.append((current_time, tokens))
        
    def get_status(self) -> Dict[str, Any]:
        """Get current rate limit status."""
        current_time = time.time()
        cutoff_time = current_time - 60
        
        recent_requests = len([t for t in self.request_timestamps if t > cutoff_time])
        recent_tokens = sum(tokens for t, tokens in self.token_usage if t > cutoff_time)
        
        return {
            "requests_used": recent_requests,
            "requests_limit": self.requests_per_minute,
            "requests_remaining": max(0, self.requests_per_minute - recent_requests),
            "tokens_used": recent_tokens,
            "tokens_limit": self.tokens_per_minute,
            "tokens_remaining": max(0, self.tokens_per_minute - recent_tokens)
        }


class ProviderError(Exception):
    """Base exception for provider errors."""
    
    def __init__(self, message: str, error_code: Optional[str] = None, retryable: bool = False):
        """
        Initialize provider error.
        
        Args:
            message: Error message
            error_code: Provider-specific error code
            retryable: Whether the error is retryable
        """
        super().__init__(message)
        self.error_code = error_code
        self.retryable = retryable


class RateLimitError(ProviderError):
    """Rate limit exceeded error."""
    
    def __init__(self, message: str = "Rate limit exceeded", retry_after: Optional[float] = None):
        super().__init__(message, error_code="rate_limit", retryable=True)
        self.retry_after = retry_after


class AuthenticationError(ProviderError):
    """Authentication error."""
    
    def __init__(self, message: str = "Authentication failed"):
        super().__init__(message, error_code="authentication", retryable=False)


class ModelNotFoundError(ProviderError):
    """Model not found error."""
    
    def __init__(self, model_name: str):
        super().__init__(f"Model not found: {model_name}", error_code="model_not_found", retryable=False)


class QuotaExceededError(ProviderError):
    """Quota exceeded error."""
    
    def __init__(self, message: str = "Quota exceeded"):
        super().__init__(message, error_code="quota_exceeded", retryable=False)


class ServiceUnavailableError(ProviderError):
    """Service unavailable error."""
    
    def __init__(self, message: str = "Service unavailable"):
        super().__init__(message, error_code="service_unavailable", retryable=True)