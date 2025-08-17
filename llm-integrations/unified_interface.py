"""
Unified LLM Interface - Single interface for all LLM providers.

This module provides a unified interface that abstracts away provider-specific
implementations and provides intelligent routing, fallback, and optimization.
"""

import asyncio
import logging
import time
import random
from typing import Dict, Any, List, Optional, AsyncGenerator, Type, Union
from dataclasses import dataclass, field
from enum import Enum

from .providers.base_provider import (
    BaseLLMProvider, LLMRequest, LLMResponse, StreamChunk, ModelInfo,
    ProviderConfig, ProviderError, RateLimitError, ServiceUnavailableError,
    ModelNotFoundError, QuotaExceededError
)

logger = logging.getLogger(__name__)


class RoutingStrategy(Enum):
    """Strategies for routing requests to providers."""
    ROUND_ROBIN = "round_robin"
    LEAST_LOADED = "least_loaded"
    FASTEST_RESPONSE = "fastest_response"
    LOWEST_COST = "lowest_cost"
    HIGHEST_QUALITY = "highest_quality"
    CUSTOM = "custom"


class FailoverStrategy(Enum):
    """Strategies for handling provider failures."""
    IMMEDIATE = "immediate"
    CIRCUIT_BREAKER = "circuit_breaker"
    WEIGHTED_RANDOM = "weighted_random"
    COST_OPTIMIZED = "cost_optimized"


@dataclass
class ProviderMetrics:
    """Metrics for a provider."""
    provider_name: str
    success_rate: float = 1.0
    average_latency: float = 0.0
    average_cost: float = 0.0
    request_count: int = 0
    error_count: int = 0
    last_error_time: float = 0.0
    circuit_breaker_open: bool = False
    circuit_breaker_failures: int = 0
    quality_score: float = 0.8


@dataclass
class RoutingConfig:
    """Configuration for request routing."""
    primary_strategy: RoutingStrategy = RoutingStrategy.LEAST_LOADED
    fallback_strategy: FailoverStrategy = FailoverStrategy.CIRCUIT_BREAKER
    enable_load_balancing: bool = True
    enable_caching: bool = True
    cache_across_providers: bool = True
    circuit_breaker_threshold: int = 5
    circuit_breaker_timeout: float = 60.0
    max_retries: int = 3
    retry_delay: float = 1.0
    quality_weight: float = 0.3
    cost_weight: float = 0.3
    latency_weight: float = 0.4


class UnifiedLLMInterface:
    """
    Unified interface for all LLM providers.
    
    Features:
    - Provider abstraction
    - Intelligent routing
    - Automatic failover
    - Load balancing
    - Cost optimization
    - Quality scoring
    - Circuit breaker pattern
    - Cross-provider caching
    """
    
    def __init__(self, routing_config: Optional[RoutingConfig] = None):
        """
        Initialize unified interface.
        
        Args:
            routing_config: Configuration for routing behavior
        """
        self.config = routing_config or RoutingConfig()
        self.providers: Dict[str, BaseLLMProvider] = {}
        self.provider_metrics: Dict[str, ProviderMetrics] = {}
        self.model_to_provider: Dict[str, str] = {}
        self.provider_priority: List[str] = []
        self.global_cache: Dict[str, Any] = {}
        self._round_robin_index = 0
        
    def register_provider(
        self,
        provider: BaseLLMProvider,
        priority: int = 50,
        enabled: bool = True
    ) -> None:
        """
        Register a provider with the unified interface.
        
        Args:
            provider: Provider instance
            priority: Provider priority (higher = more preferred)
            enabled: Whether provider is enabled
        """
        provider_name = provider.provider_name
        
        if provider_name in self.providers:
            logger.warning(f"Provider {provider_name} already registered, replacing")
            
        self.providers[provider_name] = provider
        self.provider_metrics[provider_name] = ProviderMetrics(provider_name=provider_name)
        
        # Update model mapping
        try:
            models = provider.get_available_models()
            for model in models:
                self.model_to_provider[model.name] = provider_name
        except Exception as e:
            logger.error(f"Failed to get models for {provider_name}: {e}")
            
        # Update priority list
        self.provider_priority = sorted(
            self.providers.keys(),
            key=lambda p: priority,
            reverse=True
        )
        
        logger.info(f"Registered provider: {provider_name} (priority: {priority})")
        
    def unregister_provider(self, provider_name: str) -> None:
        """Unregister a provider."""
        if provider_name in self.providers:
            # Remove from model mapping
            models_to_remove = [
                model for model, provider in self.model_to_provider.items()
                if provider == provider_name
            ]
            for model in models_to_remove:
                del self.model_to_provider[model]
                
            # Remove provider
            del self.providers[provider_name]
            del self.provider_metrics[provider_name]
            
            if provider_name in self.provider_priority:
                self.provider_priority.remove(provider_name)
                
            logger.info(f"Unregistered provider: {provider_name}")
            
    async def generate(
        self,
        request: LLMRequest,
        preferred_provider: Optional[str] = None
    ) -> LLMResponse:
        """
        Generate response using the unified interface.
        
        Args:
            request: LLM request
            preferred_provider: Preferred provider name
            
        Returns:
            LLM response
        """
        start_time = time.time()
        
        # Check cache first
        if self.config.cache_across_providers:
            cache_key = self._get_global_cache_key(request)
            cached_response = self._get_cached_response(cache_key)
            if cached_response:
                return cached_response
                
        # Select provider
        provider_name = await self._select_provider(request, preferred_provider)
        
        if not provider_name:
            raise RuntimeError("No available providers")
            
        provider = self.providers[provider_name]
        
        try:
            # Generate response
            response = await self._generate_with_retries(provider, request)
            
            # Update metrics
            response_time = time.time() - start_time
            await self._update_provider_metrics(
                provider_name, success=True, latency=response_time,
                cost=provider.estimate_cost(request, response)
            )
            
            # Cache response
            if self.config.cache_across_providers:
                self._cache_response(cache_key, response)
                
            return response
            
        except Exception as e:
            # Update metrics for failure
            await self._update_provider_metrics(provider_name, success=False)
            
            # Try fallback if configured
            if self.config.fallback_strategy != FailoverStrategy.IMMEDIATE:
                return await self._try_fallback(request, provider_name, e)
            else:
                raise e
                
    async def stream_generate(
        self,
        request: LLMRequest,
        preferred_provider: Optional[str] = None
    ) -> AsyncGenerator[StreamChunk, None]:
        """
        Generate streaming response using the unified interface.
        
        Args:
            request: LLM request
            preferred_provider: Preferred provider name
            
        Yields:
            Stream chunks
        """
        # Select provider
        provider_name = await self._select_provider(request, preferred_provider)
        
        if not provider_name:
            raise RuntimeError("No available providers")
            
        provider = self.providers[provider_name]
        start_time = time.time()
        
        try:
            async for chunk in provider.stream_generate(request):
                yield chunk
                
            # Update metrics for successful stream
            response_time = time.time() - start_time
            await self._update_provider_metrics(
                provider_name, success=True, latency=response_time
            )
            
        except Exception as e:
            await self._update_provider_metrics(provider_name, success=False)
            raise e
            
    async def batch_generate(
        self,
        requests: List[LLMRequest],
        max_concurrent: int = 10,
        distribute_across_providers: bool = True
    ) -> List[LLMResponse]:
        """
        Generate responses for multiple requests.
        
        Args:
            requests: List of requests
            max_concurrent: Maximum concurrent requests
            distribute_across_providers: Whether to distribute across providers
            
        Returns:
            List of responses
        """
        if distribute_across_providers:
            return await self._distributed_batch_generate(requests, max_concurrent)
        else:
            # Use single provider selection
            semaphore = asyncio.Semaphore(max_concurrent)
            
            async def process_request(request: LLMRequest) -> LLMResponse:
                async with semaphore:
                    return await self.generate(request)
                    
            tasks = [process_request(req) for req in requests]
            return await asyncio.gather(*tasks)
            
    def get_available_models(self) -> List[ModelInfo]:
        """Get all available models across providers."""
        all_models = []
        
        for provider in self.providers.values():
            try:
                models = provider.get_available_models()
                all_models.extend(models)
            except Exception as e:
                logger.error(f"Failed to get models from {provider.provider_name}: {e}")
                
        return all_models
        
    def get_provider_metrics(self) -> Dict[str, ProviderMetrics]:
        """Get metrics for all providers."""
        return self.provider_metrics.copy()
        
    def get_model_recommendations(
        self,
        task_complexity: str = "medium",
        latency_requirement: str = "medium",
        cost_sensitivity: str = "medium"
    ) -> List[str]:
        """
        Get model recommendations based on requirements.
        
        Args:
            task_complexity: simple, medium, complex
            latency_requirement: low, medium, high
            cost_sensitivity: low, medium, high
            
        Returns:
            List of recommended model names
        """
        all_models = self.get_available_models()
        scored_models = []
        
        for model in all_models:
            score = 0.0
            
            # Task complexity scoring
            if task_complexity == "simple":
                if "gpt-3.5" in model.name or "haiku" in model.name:
                    score += 30
                elif "gemini" in model.name:
                    score += 25
            elif task_complexity == "complex":
                if "gpt-4" in model.name or "opus" in model.name:
                    score += 30
                elif "sonnet" in model.name:
                    score += 25
            else:  # medium
                score += 20
                
            # Latency scoring
            if latency_requirement == "low":
                # Prefer faster models
                if model.max_context_length < 32000:
                    score += 20
                if "turbo" in model.name or "haiku" in model.name:
                    score += 15
            elif latency_requirement == "high":
                # Latency less important
                score += 10
                
            # Cost scoring
            if cost_sensitivity == "high":
                # Prefer cheaper models
                if model.input_cost_per_1k_tokens < 0.01:
                    score += 25
                elif model.input_cost_per_1k_tokens < 0.02:
                    score += 15
            elif cost_sensitivity == "low":
                # Cost less important
                score += 10
                
            # Provider quality scoring
            provider_name = self.model_to_provider.get(model.name)
            if provider_name and provider_name in self.provider_metrics:
                metrics = self.provider_metrics[provider_name]
                score += metrics.quality_score * 20
                
            scored_models.append((model.name, score))
            
        # Sort by score and return top models
        scored_models.sort(key=lambda x: x[1], reverse=True)
        return [model[0] for model in scored_models[:5]]
        
    async def optimize_costs(
        self,
        requests: List[LLMRequest],
        max_cost: float
    ) -> List[LLMRequest]:
        """
        Optimize requests to fit within cost budget.
        
        Args:
            requests: List of requests to optimize
            max_cost: Maximum cost budget
            
        Returns:
            Optimized requests
        """
        optimized_requests = []
        estimated_total_cost = 0.0
        
        # Sort requests by estimated cost (ascending)
        estimated_costs = []
        for request in requests:
            provider_name = self.model_to_provider.get(request.model)
            if provider_name and provider_name in self.providers:
                provider = self.providers[provider_name]
                estimated_tokens = provider.estimate_tokens(request.prompt)
                
                # Create mock response for cost estimation
                mock_response = LLMResponse(
                    model=request.model,
                    provider=provider_name
                )
                mock_response.token_usage.prompt_tokens = estimated_tokens
                mock_response.token_usage.completion_tokens = request.max_tokens or estimated_tokens // 2
                
                estimated_cost = provider.estimate_cost(request, mock_response)
                estimated_costs.append((request, estimated_cost))
            else:
                estimated_costs.append((request, 0.01))  # Default small cost
                
        # Sort by cost
        estimated_costs.sort(key=lambda x: x[1])
        
        # Add requests until budget is exceeded
        for request, cost in estimated_costs:
            if estimated_total_cost + cost <= max_cost:
                optimized_requests.append(request)
                estimated_total_cost += cost
            else:
                # Try to find a cheaper model for this request
                cheaper_models = self._find_cheaper_models(request.model)
                
                for cheaper_model in cheaper_models:
                    request.model = cheaper_model
                    
                    # Recalculate cost
                    provider_name = self.model_to_provider.get(cheaper_model)
                    if provider_name and provider_name in self.providers:
                        provider = self.providers[provider_name]
                        mock_response.model = cheaper_model
                        cheaper_cost = provider.estimate_cost(request, mock_response)
                        
                        if estimated_total_cost + cheaper_cost <= max_cost:
                            optimized_requests.append(request)
                            estimated_total_cost += cheaper_cost
                            break
                            
        return optimized_requests
        
    async def _select_provider(
        self,
        request: LLMRequest,
        preferred_provider: Optional[str] = None
    ) -> Optional[str]:
        """Select the best provider for a request."""
        
        # Use preferred provider if specified and available
        if preferred_provider and preferred_provider in self.providers:
            if not self._is_circuit_breaker_open(preferred_provider):
                return preferred_provider
                
        # Find providers that support the requested model
        available_providers = []
        
        if request.model:
            provider_name = self.model_to_provider.get(request.model)
            if provider_name and provider_name in self.providers:
                if not self._is_circuit_breaker_open(provider_name):
                    available_providers.append(provider_name)
        
        # If no specific model or model not found, use all available providers
        if not available_providers:
            available_providers = [
                name for name in self.provider_priority
                if not self._is_circuit_breaker_open(name)
            ]
            
        if not available_providers:
            return None
            
        # Apply routing strategy
        if self.config.primary_strategy == RoutingStrategy.ROUND_ROBIN:
            return self._round_robin_selection(available_providers)
        elif self.config.primary_strategy == RoutingStrategy.LEAST_LOADED:
            return self._least_loaded_selection(available_providers)
        elif self.config.primary_strategy == RoutingStrategy.FASTEST_RESPONSE:
            return self._fastest_response_selection(available_providers)
        elif self.config.primary_strategy == RoutingStrategy.LOWEST_COST:
            return self._lowest_cost_selection(available_providers, request)
        elif self.config.primary_strategy == RoutingStrategy.HIGHEST_QUALITY:
            return self._highest_quality_selection(available_providers)
        else:
            return available_providers[0] if available_providers else None
            
    def _round_robin_selection(self, providers: List[str]) -> str:
        """Round-robin provider selection."""
        if not providers:
            return None
            
        selected = providers[self._round_robin_index % len(providers)]
        self._round_robin_index += 1
        return selected
        
    def _least_loaded_selection(self, providers: List[str]) -> str:
        """Select provider with lowest current load."""
        if not providers:
            return None
            
        # Use request count as load indicator
        load_scores = []
        for provider_name in providers:
            metrics = self.provider_metrics[provider_name]
            load_scores.append((provider_name, metrics.request_count))
            
        load_scores.sort(key=lambda x: x[1])
        return load_scores[0][0]
        
    def _fastest_response_selection(self, providers: List[str]) -> str:
        """Select provider with fastest average response time."""
        if not providers:
            return None
            
        latency_scores = []
        for provider_name in providers:
            metrics = self.provider_metrics[provider_name]
            latency_scores.append((provider_name, metrics.average_latency))
            
        latency_scores.sort(key=lambda x: x[1])
        return latency_scores[0][0]
        
    def _lowest_cost_selection(self, providers: List[str], request: LLMRequest) -> str:
        """Select provider with lowest estimated cost."""
        if not providers:
            return None
            
        cost_scores = []
        for provider_name in providers:
            metrics = self.provider_metrics[provider_name]
            cost_scores.append((provider_name, metrics.average_cost))
            
        cost_scores.sort(key=lambda x: x[1])
        return cost_scores[0][0]
        
    def _highest_quality_selection(self, providers: List[str]) -> str:
        """Select provider with highest quality score."""
        if not providers:
            return None
            
        quality_scores = []
        for provider_name in providers:
            metrics = self.provider_metrics[provider_name]
            # Combine quality score with success rate
            combined_score = metrics.quality_score * metrics.success_rate
            quality_scores.append((provider_name, combined_score))
            
        quality_scores.sort(key=lambda x: x[1], reverse=True)
        return quality_scores[0][0]
        
    async def _generate_with_retries(
        self,
        provider: BaseLLMProvider,
        request: LLMRequest
    ) -> LLMResponse:
        """Generate response with retries."""
        max_retries = self.config.max_retries
        last_exception = None
        
        for attempt in range(max_retries + 1):
            try:
                return await provider.generate(request)
                
            except (RateLimitError, ServiceUnavailableError) as e:
                last_exception = e
                
                if attempt < max_retries:
                    delay = self.config.retry_delay * (2 ** attempt)
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s")
                    await asyncio.sleep(delay)
                else:
                    break
                    
            except Exception as e:
                # Non-retryable error
                raise e
                
        if last_exception:
            raise last_exception
            
    async def _try_fallback(
        self,
        request: LLMRequest,
        failed_provider: str,
        original_error: Exception
    ) -> LLMResponse:
        """Try fallback providers."""
        available_providers = [
            name for name in self.provider_priority
            if name != failed_provider and not self._is_circuit_breaker_open(name)
        ]
        
        if not available_providers:
            raise original_error
            
        # If model is provider-specific, find alternative models
        if request.model and request.model not in self.model_to_provider:
            alternative_models = self._find_alternative_models(request.model)
            if alternative_models:
                request.model = alternative_models[0]
                
        for provider_name in available_providers:
            try:
                provider = self.providers[provider_name]
                return await provider.generate(request)
                
            except Exception as e:
                logger.warning(f"Fallback provider {provider_name} failed: {e}")
                continue
                
        # All fallbacks failed
        raise original_error
        
    async def _distributed_batch_generate(
        self,
        requests: List[LLMRequest],
        max_concurrent: int
    ) -> List[LLMResponse]:
        """Distribute batch requests across providers."""
        # Group requests by provider
        provider_groups = {}
        
        for i, request in enumerate(requests):
            provider_name = await self._select_provider(request)
            if provider_name:
                if provider_name not in provider_groups:
                    provider_groups[provider_name] = []
                provider_groups[provider_name].append((i, request))
                
        # Process each group concurrently
        semaphore = asyncio.Semaphore(max_concurrent)
        tasks = []
        
        async def process_provider_group(provider_name: str, provider_requests: List):
            provider = self.providers[provider_name]
            group_responses = []
            
            for original_index, request in provider_requests:
                async with semaphore:
                    try:
                        response = await provider.generate(request)
                        group_responses.append((original_index, response))
                    except Exception as e:
                        logger.error(f"Request failed in batch: {e}")
                        # Create error response
                        error_response = LLMResponse(
                            content=f"Error: {str(e)}",
                            finish_reason="error",
                            model=request.model,
                            provider=provider_name
                        )
                        group_responses.append((original_index, error_response))
                        
            return group_responses
            
        # Start all provider groups
        for provider_name, provider_requests in provider_groups.items():
            task = process_provider_group(provider_name, provider_requests)
            tasks.append(task)
            
        # Wait for all groups to complete
        all_group_results = await asyncio.gather(*tasks)
        
        # Reconstruct original order
        responses = [None] * len(requests)
        for group_results in all_group_results:
            for original_index, response in group_results:
                responses[original_index] = response
                
        return responses
        
    def _is_circuit_breaker_open(self, provider_name: str) -> bool:
        """Check if circuit breaker is open for provider."""
        if provider_name not in self.provider_metrics:
            return False
            
        metrics = self.provider_metrics[provider_name]
        
        if metrics.circuit_breaker_open:
            # Check if timeout has passed
            if time.time() - metrics.last_error_time > self.config.circuit_breaker_timeout:
                metrics.circuit_breaker_open = False
                metrics.circuit_breaker_failures = 0
                logger.info(f"Circuit breaker closed for {provider_name}")
                return False
            return True
            
        return False
        
    async def _update_provider_metrics(
        self,
        provider_name: str,
        success: bool,
        latency: float = 0.0,
        cost: float = 0.0
    ) -> None:
        """Update provider metrics."""
        if provider_name not in self.provider_metrics:
            return
            
        metrics = self.provider_metrics[provider_name]
        
        # Update request count
        metrics.request_count += 1
        
        if success:
            # Update success rate (exponential moving average)
            alpha = 0.1
            metrics.success_rate = alpha * 1.0 + (1 - alpha) * metrics.success_rate
            
            # Update average latency
            if metrics.average_latency == 0:
                metrics.average_latency = latency
            else:
                metrics.average_latency = alpha * latency + (1 - alpha) * metrics.average_latency
                
            # Update average cost
            if cost > 0:
                if metrics.average_cost == 0:
                    metrics.average_cost = cost
                else:
                    metrics.average_cost = alpha * cost + (1 - alpha) * metrics.average_cost
                    
            # Reset circuit breaker
            metrics.circuit_breaker_failures = 0
            
        else:
            # Update error metrics
            metrics.error_count += 1
            metrics.success_rate = alpha * 0.0 + (1 - alpha) * metrics.success_rate
            metrics.last_error_time = time.time()
            metrics.circuit_breaker_failures += 1
            
            # Check circuit breaker threshold
            if metrics.circuit_breaker_failures >= self.config.circuit_breaker_threshold:
                metrics.circuit_breaker_open = True
                logger.warning(f"Circuit breaker opened for {provider_name}")
                
    def _get_global_cache_key(self, request: LLMRequest) -> str:
        """Generate global cache key."""
        import hashlib
        
        cache_data = {
            "prompt": request.prompt,
            "messages": request.messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "system_message": request.system_message
        }
        
        cache_str = str(sorted(cache_data.items()))
        return hashlib.md5(cache_str.encode()).hexdigest()
        
    def _get_cached_response(self, cache_key: str) -> Optional[LLMResponse]:
        """Get cached response."""
        if cache_key in self.global_cache:
            cached_item = self.global_cache[cache_key]
            
            # Check if expired
            if time.time() - cached_item["timestamp"] < 3600:  # 1 hour TTL
                response = cached_item["response"]
                response.cached = True
                return response
            else:
                del self.global_cache[cache_key]
                
        return None
        
    def _cache_response(self, cache_key: str, response: LLMResponse) -> None:
        """Cache response globally."""
        self.global_cache[cache_key] = {
            "response": response,
            "timestamp": time.time()
        }
        
        # Simple cache management
        if len(self.global_cache) > 1000:
            oldest_keys = sorted(
                self.global_cache.keys(),
                key=lambda k: self.global_cache[k]["timestamp"]
            )[:100]
            
            for key in oldest_keys:
                del self.global_cache[key]
                
    def _find_cheaper_models(self, model_name: str) -> List[str]:
        """Find cheaper alternative models."""
        all_models = self.get_available_models()
        
        # Get current model info
        current_model = None
        for model in all_models:
            if model.name == model_name:
                current_model = model
                break
                
        if not current_model:
            return []
            
        # Find cheaper alternatives
        cheaper_models = []
        for model in all_models:
            if (model.input_cost_per_1k_tokens < current_model.input_cost_per_1k_tokens and
                model.model_type == current_model.model_type):
                cheaper_models.append(model.name)
                
        # Sort by cost
        cheaper_models.sort(key=lambda m: next(
            (model.input_cost_per_1k_tokens for model in all_models if model.name == m),
            0
        ))
        
        return cheaper_models
        
    def _find_alternative_models(self, model_name: str) -> List[str]:
        """Find alternative models with similar capabilities."""
        all_models = self.get_available_models()
        
        # Simple heuristic based on model names
        alternatives = []
        
        if "gpt-4" in model_name:
            alternatives = ["claude-3-opus", "claude-3-sonnet", "gemini-pro"]
        elif "gpt-3.5" in model_name:
            alternatives = ["claude-3-haiku", "gemini-pro"]
        elif "claude" in model_name:
            alternatives = ["gpt-4", "gpt-3.5-turbo", "gemini-pro"]
        elif "gemini" in model_name:
            alternatives = ["gpt-3.5-turbo", "claude-3-haiku"]
            
        # Filter to only available models
        available_alternatives = []
        available_model_names = {model.name for model in all_models}
        
        for alt in alternatives:
            if alt in available_model_names:
                available_alternatives.append(alt)
                
        return available_alternatives