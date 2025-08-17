"""
OpenAI Provider - Integration with OpenAI's API.

This module provides integration with OpenAI's GPT models including GPT-4,
GPT-3.5-turbo, and other models with support for chat completions, streaming,
and function calling.
"""

import asyncio
import logging
import json
from typing import Dict, Any, List, Optional, AsyncGenerator
import aiohttp

from .base_provider import (
    BaseLLMProvider, LLMRequest, LLMResponse, StreamChunk, ModelInfo,
    ProviderConfig, TokenUsage, ModelType, ProviderError, RateLimitError,
    AuthenticationError, QuotaExceededError, ServiceUnavailableError
)

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseLLMProvider):
    """
    OpenAI API provider implementation.
    
    Supports:
    - GPT-4 and GPT-3.5-turbo models
    - Chat completions
    - Streaming responses
    - Function calling
    - Vision capabilities (GPT-4V)
    """
    
    def __init__(self, config: ProviderConfig):
        """
        Initialize OpenAI provider.
        
        Args:
            config: Provider configuration with OpenAI API key
        """
        super().__init__(config)
        
        if not config.api_key:
            raise ValueError("OpenAI API key is required")
            
        self.api_base = config.api_base or "https://api.openai.com/v1"
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Model configurations
        self._models = [
            ModelInfo(
                name="gpt-4",
                provider="openai",
                model_type=ModelType.CHAT,
                max_context_length=8192,
                input_cost_per_1k_tokens=0.03,
                output_cost_per_1k_tokens=0.06,
                supports_streaming=True,
                supports_functions=True,
                description="Most capable GPT-4 model"
            ),
            ModelInfo(
                name="gpt-4-turbo",
                provider="openai",
                model_type=ModelType.CHAT,
                max_context_length=128000,
                input_cost_per_1k_tokens=0.01,
                output_cost_per_1k_tokens=0.03,
                supports_streaming=True,
                supports_functions=True,
                supports_vision=True,
                description="Latest GPT-4 Turbo with vision"
            ),
            ModelInfo(
                name="gpt-3.5-turbo",
                provider="openai",
                model_type=ModelType.CHAT,
                max_context_length=16384,
                input_cost_per_1k_tokens=0.0015,
                output_cost_per_1k_tokens=0.002,
                supports_streaming=True,
                supports_functions=True,
                description="Fast and efficient model"
            ),
            ModelInfo(
                name="gpt-3.5-turbo-16k",
                provider="openai",
                model_type=ModelType.CHAT,
                max_context_length=16384,
                input_cost_per_1k_tokens=0.003,
                output_cost_per_1k_tokens=0.004,
                supports_streaming=True,
                supports_functions=True,
                description="Extended context window version"
            )
        ]
        
    async def _ensure_session(self) -> aiohttp.ClientSession:
        """Ensure HTTP session is initialized."""
        if self.session is None or self.session.closed:
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "ai-agent-examples/1.0"
            }
            
            if self.config.organization:
                headers["OpenAI-Organization"] = self.config.organization
                
            headers.update(self.config.custom_headers)
            
            timeout = aiohttp.ClientTimeout(total=self.config.timeout)
            
            connector = None
            if self.config.proxy_url:
                connector = aiohttp.ProxyConnector(self.config.proxy_url)
                
            self.session = aiohttp.ClientSession(
                headers=headers,
                timeout=timeout,
                connector=connector
            )
            
        return self.session
        
    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate response using OpenAI API."""
        # Check cache first
        cache_key = self.get_cache_key(request)
        cached_response = await self._get_cached_response(cache_key)
        if cached_response:
            return cached_response
            
        # Estimate tokens for rate limiting
        estimated_tokens = self.estimate_tokens(request.prompt or str(request.messages))
        await self._apply_rate_limiting(estimated_tokens)
        
        # Generate response with retries
        response = await self._retry_with_backoff(
            lambda: self._generate_internal(request)
        )
        
        # Cache response
        self._cache_response(cache_key, response)
        
        # Update stats
        self._update_usage_stats(response)
        
        return response
        
    async def _generate_internal(self, request: LLMRequest) -> LLMResponse:
        """Internal generation method."""
        session = await self._ensure_session()
        
        # Prepare request payload
        payload = self._prepare_payload(request)
        
        try:
            async with session.post(
                f"{self.api_base}/chat/completions",
                json=payload
            ) as response:
                
                if response.status == 401:
                    raise AuthenticationError("Invalid API key")
                elif response.status == 429:
                    retry_after = response.headers.get("Retry-After")
                    raise RateLimitError(
                        "Rate limit exceeded",
                        retry_after=float(retry_after) if retry_after else None
                    )
                elif response.status == 402:
                    raise QuotaExceededError("Quota exceeded")
                elif response.status >= 500:
                    raise ServiceUnavailableError(f"OpenAI service error: {response.status}")
                elif response.status != 200:
                    error_text = await response.text()
                    raise ProviderError(f"OpenAI API error: {error_text}")
                    
                response_data = await response.json()
                return self._parse_response(response_data, request)
                
        except aiohttp.ClientError as e:
            raise ServiceUnavailableError(f"Network error: {str(e)}")
            
    async def stream_generate(self, request: LLMRequest) -> AsyncGenerator[StreamChunk, None]:
        """Generate streaming response."""
        session = await self._ensure_session()
        
        # Prepare streaming payload
        payload = self._prepare_payload(request)
        payload["stream"] = True
        
        try:
            async with session.post(
                f"{self.api_base}/chat/completions",
                json=payload
            ) as response:
                
                if response.status != 200:
                    error_text = await response.text()
                    raise ProviderError(f"OpenAI streaming error: {error_text}")
                    
                async for line in response.content:
                    line = line.decode('utf-8').strip()
                    
                    if line.startswith("data: "):
                        data_str = line[6:]  # Remove "data: " prefix
                        
                        if data_str == "[DONE]":
                            break
                            
                        try:
                            data = json.loads(data_str)
                            chunk = self._parse_stream_chunk(data)
                            if chunk:
                                yield chunk
                                
                        except json.JSONDecodeError:
                            continue
                            
        except aiohttp.ClientError as e:
            raise ServiceUnavailableError(f"Streaming network error: {str(e)}")
            
    def get_available_models(self) -> List[ModelInfo]:
        """Get list of available OpenAI models."""
        return self._models.copy()
        
    async def validate_config(self) -> bool:
        """Validate OpenAI configuration."""
        try:
            session = await self._ensure_session()
            
            async with session.get(f"{self.api_base}/models") as response:
                return response.status == 200
                
        except Exception as e:
            logger.error(f"OpenAI config validation failed: {e}")
            return False
            
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for OpenAI models.
        
        Uses a more accurate estimation for OpenAI's tokenizer.
        """
        # More accurate estimation for OpenAI models
        # Based on GPT tokenizer characteristics
        
        # Count words and characters
        words = text.split()
        chars = len(text)
        
        # OpenAI models typically use ~3.5 chars per token
        char_based_estimate = chars / 3.5
        
        # Word-based estimate (considering subword tokenization)
        word_based_estimate = len(words) * 1.3
        
        # Use the higher estimate for safety
        return int(max(char_based_estimate, word_based_estimate))
        
    def _prepare_payload(self, request: LLMRequest) -> Dict[str, Any]:
        """Prepare OpenAI API payload."""
        payload = {
            "model": request.model,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "frequency_penalty": request.frequency_penalty,
            "presence_penalty": request.presence_penalty
        }
        
        # Handle max_tokens
        if request.max_tokens:
            payload["max_tokens"] = request.max_tokens
            
        # Handle stop sequences
        if request.stop_sequences:
            payload["stop"] = request.stop_sequences
            
        # Prepare messages
        messages = []
        
        # Add system message
        if request.system_message:
            messages.append({
                "role": "system",
                "content": request.system_message
            })
            
        # Add provided messages or convert prompt
        if request.messages:
            messages.extend(request.messages)
        elif request.prompt:
            messages.append({
                "role": "user",
                "content": request.prompt
            })
            
        payload["messages"] = messages
        
        # Handle functions
        if request.functions:
            payload["functions"] = request.functions
            
            if request.function_call:
                payload["function_call"] = request.function_call
                
        # Handle response format
        if request.response_format.value == "json":
            payload["response_format"] = {"type": "json_object"}
            
        # Add user ID for monitoring
        if request.user_id:
            payload["user"] = request.user_id
            
        return payload
        
    def _parse_response(self, response_data: Dict[str, Any], request: LLMRequest) -> LLMResponse:
        """Parse OpenAI API response."""
        choice = response_data["choices"][0]
        usage = response_data.get("usage", {})
        
        # Extract content
        message = choice.get("message", {})
        content = message.get("content", "")
        
        # Handle function calls
        function_call = None
        if "function_call" in message:
            function_call = message["function_call"]
            
        # Create token usage
        token_usage = TokenUsage(
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            total_tokens=usage.get("total_tokens", 0)
        )
        
        return LLMResponse(
            content=content,
            finish_reason=choice.get("finish_reason", "stop"),
            model=response_data.get("model", request.model),
            provider="openai",
            token_usage=token_usage,
            function_call=function_call,
            request_id=response_data.get("id", ""),
            metadata={
                "created": response_data.get("created"),
                "object": response_data.get("object")
            }
        )
        
    def _parse_stream_chunk(self, data: Dict[str, Any]) -> Optional[StreamChunk]:
        """Parse streaming response chunk."""
        if "choices" not in data or not data["choices"]:
            return None
            
        choice = data["choices"][0]
        delta = choice.get("delta", {})
        
        content = delta.get("content", "")
        finish_reason = choice.get("finish_reason")
        
        return StreamChunk(
            content=content,
            finish_reason=finish_reason,
            is_final=finish_reason is not None,
            metadata={
                "id": data.get("id"),
                "created": data.get("created")
            }
        )
        
    async def __aenter__(self):
        """Async context manager entry."""
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session and not self.session.closed:
            await self.session.close()