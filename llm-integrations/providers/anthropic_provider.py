"""
Anthropic Provider - Integration with Anthropic's Claude API.

This module provides integration with Anthropic's Claude models including
Claude-3 Opus, Sonnet, and Haiku with support for large context windows
and advanced reasoning capabilities.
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


class AnthropicProvider(BaseLLMProvider):
    """
    Anthropic Claude API provider implementation.
    
    Supports:
    - Claude-3 models (Opus, Sonnet, Haiku)
    - Large context windows (up to 200k tokens)
    - Streaming responses
    - System prompts
    - Advanced reasoning
    """
    
    def __init__(self, config: ProviderConfig):
        """
        Initialize Anthropic provider.
        
        Args:
            config: Provider configuration with Anthropic API key
        """
        super().__init__(config)
        
        if not config.api_key:
            raise ValueError("Anthropic API key is required")
            
        self.api_base = config.api_base or "https://api.anthropic.com"
        self.api_version = config.api_version or "2023-06-01"
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Model configurations
        self._models = [
            ModelInfo(
                name="claude-3-opus-20240229",
                provider="anthropic",
                model_type=ModelType.CHAT,
                max_context_length=200000,
                input_cost_per_1k_tokens=0.015,
                output_cost_per_1k_tokens=0.075,
                supports_streaming=True,
                supports_vision=True,
                description="Most powerful Claude model for complex tasks"
            ),
            ModelInfo(
                name="claude-3-sonnet-20240229",
                provider="anthropic",
                model_type=ModelType.CHAT,
                max_context_length=200000,
                input_cost_per_1k_tokens=0.003,
                output_cost_per_1k_tokens=0.015,
                supports_streaming=True,
                supports_vision=True,
                description="Balanced performance and speed"
            ),
            ModelInfo(
                name="claude-3-haiku-20240307",
                provider="anthropic",
                model_type=ModelType.CHAT,
                max_context_length=200000,
                input_cost_per_1k_tokens=0.00025,
                output_cost_per_1k_tokens=0.00125,
                supports_streaming=True,
                supports_vision=True,
                description="Fastest Claude model for simple tasks"
            ),
            # Simplified model names
            ModelInfo(
                name="claude-3-opus",
                provider="anthropic",
                model_type=ModelType.CHAT,
                max_context_length=200000,
                input_cost_per_1k_tokens=0.015,
                output_cost_per_1k_tokens=0.075,
                supports_streaming=True,
                supports_vision=True,
                description="Most powerful Claude model (alias)"
            ),
            ModelInfo(
                name="claude-3-sonnet",
                provider="anthropic",
                model_type=ModelType.CHAT,
                max_context_length=200000,
                input_cost_per_1k_tokens=0.003,
                output_cost_per_1k_tokens=0.015,
                supports_streaming=True,
                supports_vision=True,
                description="Balanced performance (alias)"
            ),
            ModelInfo(
                name="claude-3-haiku",
                provider="anthropic",
                model_type=ModelType.CHAT,
                max_context_length=200000,
                input_cost_per_1k_tokens=0.00025,
                output_cost_per_1k_tokens=0.00125,
                supports_streaming=True,
                supports_vision=True,
                description="Fastest Claude model (alias)"
            )
        ]
        
    async def _ensure_session(self) -> aiohttp.ClientSession:
        """Ensure HTTP session is initialized."""
        if self.session is None or self.session.closed:
            headers = {
                "x-api-key": self.config.api_key,
                "Content-Type": "application/json",
                "anthropic-version": self.api_version,
                "User-Agent": "ai-agent-examples/1.0"
            }
            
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
        """Generate response using Anthropic API."""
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
                f"{self.api_base}/v1/messages",
                json=payload
            ) as response:
                
                if response.status == 401:
                    raise AuthenticationError("Invalid API key")
                elif response.status == 429:
                    retry_after = response.headers.get("retry-after")
                    raise RateLimitError(
                        "Rate limit exceeded",
                        retry_after=float(retry_after) if retry_after else None
                    )
                elif response.status == 402:
                    raise QuotaExceededError("Quota exceeded")
                elif response.status >= 500:
                    raise ServiceUnavailableError(f"Anthropic service error: {response.status}")
                elif response.status != 200:
                    error_text = await response.text()
                    raise ProviderError(f"Anthropic API error: {error_text}")
                    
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
                f"{self.api_base}/v1/messages",
                json=payload
            ) as response:
                
                if response.status != 200:
                    error_text = await response.text()
                    raise ProviderError(f"Anthropic streaming error: {error_text}")
                    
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
        """Get list of available Anthropic models."""
        return self._models.copy()
        
    async def validate_config(self) -> bool:
        """Validate Anthropic configuration."""
        try:
            # Try a simple request to validate
            test_request = LLMRequest(
                prompt="Hello",
                model="claude-3-haiku",
                max_tokens=5
            )
            
            await self._generate_internal(test_request)
            return True
            
        except AuthenticationError:
            return False
        except Exception as e:
            logger.error(f"Anthropic config validation failed: {e}")
            return False
            
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for Anthropic models.
        
        Claude models have similar tokenization to other modern LLMs.
        """
        # Claude tokenization is similar to OpenAI
        words = text.split()
        chars = len(text)
        
        # Anthropic models use roughly 3.5-4 chars per token
        char_based_estimate = chars / 3.7
        word_based_estimate = len(words) * 1.3
        
        return int(max(char_based_estimate, word_based_estimate))
        
    def _prepare_payload(self, request: LLMRequest) -> Dict[str, Any]:
        """Prepare Anthropic API payload."""
        # Map model names to full versions
        model_mapping = {
            "claude-3-opus": "claude-3-opus-20240229",
            "claude-3-sonnet": "claude-3-sonnet-20240229",
            "claude-3-haiku": "claude-3-haiku-20240307"
        }
        
        model = model_mapping.get(request.model, request.model)
        
        payload = {
            "model": model,
            "max_tokens": request.max_tokens or 1024,  # Required for Anthropic
            "temperature": request.temperature,
            "top_p": request.top_p
        }
        
        # Handle stop sequences
        if request.stop_sequences:
            payload["stop_sequences"] = request.stop_sequences
            
        # Prepare messages
        messages = []
        
        # Convert prompt to messages if needed
        if request.messages:
            messages = request.messages.copy()
        elif request.prompt:
            messages = [{"role": "user", "content": request.prompt}]
            
        # Add system message if provided
        if request.system_message:
            payload["system"] = request.system_message
            
        payload["messages"] = messages
        
        return payload
        
    def _parse_response(self, response_data: Dict[str, Any], request: LLMRequest) -> LLMResponse:
        """Parse Anthropic API response."""
        content = ""
        
        # Extract content from response
        if "content" in response_data and response_data["content"]:
            # Claude returns content as a list of content blocks
            content_blocks = response_data["content"]
            if content_blocks and isinstance(content_blocks, list):
                # Get the first text block
                for block in content_blocks:
                    if block.get("type") == "text":
                        content = block.get("text", "")
                        break
                        
        # Extract usage information
        usage = response_data.get("usage", {})
        token_usage = TokenUsage(
            prompt_tokens=usage.get("input_tokens", 0),
            completion_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        )
        
        return LLMResponse(
            content=content,
            finish_reason=response_data.get("stop_reason", "end_turn"),
            model=response_data.get("model", request.model),
            provider="anthropic",
            token_usage=token_usage,
            request_id=response_data.get("id", ""),
            metadata={
                "type": response_data.get("type"),
                "role": response_data.get("role")
            }
        )
        
    def _parse_stream_chunk(self, data: Dict[str, Any]) -> Optional[StreamChunk]:
        """Parse streaming response chunk."""
        event_type = data.get("type")
        
        if event_type == "content_block_delta":
            delta = data.get("delta", {})
            if delta.get("type") == "text_delta":
                return StreamChunk(
                    content=delta.get("text", ""),
                    is_final=False
                )
                
        elif event_type == "message_stop":
            return StreamChunk(
                content="",
                finish_reason="end_turn",
                is_final=True
            )
            
        return None
        
    async def __aenter__(self):
        """Async context manager entry."""
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session and not self.session.closed:
            await self.session.close()