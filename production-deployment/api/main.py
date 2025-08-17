"""
FastAPI Application - Production-ready API for AI Agent system.

This module provides a comprehensive REST API for managing and interacting
with AI agents, including authentication, rate limiting, monitoring, and
real-time capabilities.
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Dict, Any, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import redis.asyncio as redis
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from prometheus_client.openmetrics.exposition import CONTENT_TYPE_LATEST

# Import our modules
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from multi_agent_collaboration.orchestrator import AgentOrchestrator
from agent_evaluation.metrics.performance_metrics import PerformanceCollector
from agent_evaluation.metrics.cost_metrics import CostTracker
from llm_integrations.unified_interface import UnifiedLLMInterface, RoutingConfig
from llm_integrations.providers.openai_provider import OpenAIProvider
from llm_integrations.providers.anthropic_provider import AnthropicProvider
from llm_integrations.providers.base_provider import ProviderConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter('ai_agent_requests_total', 'Total requests', ['method', 'endpoint', 'status'])
REQUEST_DURATION = Histogram('ai_agent_request_duration_seconds', 'Request duration')
ACTIVE_AGENTS = Gauge('ai_agent_active_agents', 'Number of active agents')
ACTIVE_WORKFLOWS = Gauge('ai_agent_active_workflows', 'Number of active workflows')

# Global variables
orchestrator: Optional[AgentOrchestrator] = None
performance_collector: Optional[PerformanceCollector] = None
cost_tracker: Optional[CostTracker] = None
llm_interface: Optional[UnifiedLLMInterface] = None
redis_client: Optional[redis.Redis] = None

# Security
security = HTTPBearer()


class AgentRequest(BaseModel):
    """Request model for agent interactions."""
    agent_id: str = Field(..., description="Agent identifier")
    message_type: str = Field(..., description="Type of message")
    payload: Dict[str, Any] = Field(default_factory=dict, description="Message payload")
    timeout: Optional[float] = Field(default=30.0, description="Request timeout")
    priority: Optional[int] = Field(default=1, description="Request priority")


class WorkflowRequest(BaseModel):
    """Request model for workflow execution."""
    workflow_name: str = Field(..., description="Workflow name")
    data: Dict[str, Any] = Field(default_factory=dict, description="Workflow input data")
    timeout: Optional[float] = Field(default=120.0, description="Workflow timeout")


class LLMRequest(BaseModel):
    """Request model for LLM generation."""
    prompt: Optional[str] = Field(None, description="Text prompt")
    messages: Optional[List[Dict[str, str]]] = Field(None, description="Chat messages")
    model: str = Field(..., description="Model name")
    max_tokens: Optional[int] = Field(default=1000, description="Maximum tokens")
    temperature: float = Field(default=0.7, description="Temperature")
    stream: bool = Field(default=False, description="Enable streaming")
    preferred_provider: Optional[str] = Field(None, description="Preferred provider")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting AI Agent API")
    
    global orchestrator, performance_collector, cost_tracker, llm_interface, redis_client
    
    try:
        # Initialize Redis
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        redis_client = await redis.from_url(redis_url)
        await redis_client.ping()
        logger.info("Connected to Redis")
        
        # Initialize components
        orchestrator = AgentOrchestrator(redis_url=redis_url)
        await orchestrator.initialize()
        
        performance_collector = PerformanceCollector()
        await performance_collector.start_collection()
        
        cost_tracker = CostTracker()
        
        # Initialize LLM interface
        llm_interface = UnifiedLLMInterface(RoutingConfig())
        
        # Register providers if API keys are available
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            openai_provider = OpenAIProvider(ProviderConfig(api_key=openai_key))
            llm_interface.register_provider(openai_provider, priority=80)
            logger.info("Registered OpenAI provider")
            
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        if anthropic_key:
            anthropic_provider = AnthropicProvider(ProviderConfig(api_key=anthropic_key))
            llm_interface.register_provider(anthropic_provider, priority=75)
            logger.info("Registered Anthropic provider")
            
        logger.info("Application startup complete")
        
    except Exception as e:
        logger.error(f"Startup failed: {e}")
        raise
        
    yield
    
    # Shutdown
    logger.info("Shutting down AI Agent API")
    
    try:
        if orchestrator:
            await orchestrator.shutdown()
            
        if performance_collector:
            await performance_collector.stop_collection()
            
        if redis_client:
            await redis_client.close()
            
        logger.info("Application shutdown complete")
        
    except Exception as e:
        logger.error(f"Shutdown error: {e}")


# Create FastAPI application
app = FastAPI(
    title="AI Agent Examples API",
    description="Production-ready API for AI agent management and interaction",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(GZipMiddleware, minimum_size=1000)


# Middleware for metrics and monitoring
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Middleware to collect request metrics."""
    start_time = time.time()
    
    # Process request
    response = await call_next(request)
    
    # Record metrics
    duration = time.time() - start_time
    REQUEST_DURATION.observe(duration)
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    
    return response


# Authentication dependency
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Validate API token."""
    # In production, implement proper JWT validation
    token = credentials.credentials
    
    # Simple token validation for demo
    valid_tokens = os.getenv("API_TOKENS", "demo-token").split(",")
    
    if token not in valid_tokens:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token"
        )
        
    return {"user_id": "demo-user", "token": token}


# Rate limiting dependency
class RateLimiter:
    def __init__(self, max_requests: int = 100, window: int = 60):
        self.max_requests = max_requests
        self.window = window
        
    async def __call__(self, request: Request):
        """Rate limiting based on IP address."""
        if not redis_client:
            return  # Skip if Redis not available
            
        client_ip = request.client.host
        key = f"rate_limit:{client_ip}"
        
        try:
            current = await redis_client.get(key)
            
            if current is None:
                await redis_client.setex(key, self.window, 1)
            else:
                count = int(current)
                if count >= self.max_requests:
                    raise HTTPException(
                        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                        detail="Rate limit exceeded"
                    )
                await redis_client.incr(key)
                
        except redis.RedisError:
            # If Redis fails, allow the request
            pass


rate_limiter = RateLimiter()


# Health check endpoint
@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint."""
    health_status = {
        "status": "healthy",
        "timestamp": time.time(),
        "version": "1.0.0",
        "services": {}
    }
    
    # Check Redis
    try:
        if redis_client:
            await redis_client.ping()
            health_status["services"]["redis"] = "healthy"
        else:
            health_status["services"]["redis"] = "unavailable"
    except Exception as e:
        health_status["services"]["redis"] = f"unhealthy: {str(e)}"
        health_status["status"] = "degraded"
        
    # Check orchestrator
    try:
        if orchestrator:
            metrics = await orchestrator.get_metrics()
            health_status["services"]["orchestrator"] = {
                "status": "healthy",
                "active_workflows": metrics.get("active_workflows", 0),
                "registered_agents": metrics.get("registered_agents", 0)
            }
        else:
            health_status["services"]["orchestrator"] = "unavailable"
    except Exception as e:
        health_status["services"]["orchestrator"] = f"unhealthy: {str(e)}"
        health_status["status"] = "degraded"
        
    return health_status


# Metrics endpoint for Prometheus
@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    # Update gauges
    if orchestrator:
        try:
            metrics = await orchestrator.get_metrics()
            ACTIVE_WORKFLOWS.set(metrics.get("active_workflows", 0))
            ACTIVE_AGENTS.set(metrics.get("registered_agents", 0))
        except Exception:
            pass
            
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Agent interaction endpoints
@app.post("/agents/{agent_id}/message", tags=["Agents"])
async def send_agent_message(
    agent_id: str,
    request: AgentRequest,
    background_tasks: BackgroundTasks,
    user=Depends(get_current_user),
    _=Depends(rate_limiter)
):
    """Send message to a specific agent."""
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Orchestrator not available")
        
    try:
        # Record performance
        request_id = f"req_{int(time.time() * 1000)}"
        if performance_collector:
            performance_collector.record_request_start(agent_id, request_id)
            
        # Send message
        response = await orchestrator.send_message(
            sender="api",
            recipient=agent_id,
            message_type=request.message_type,
            payload=request.payload,
            timeout=request.timeout,
            wait_response=True
        )
        
        # Record completion
        if performance_collector:
            background_tasks.add_task(
                performance_collector.record_request_end,
                agent_id, request_id, success=True
            )
            
        if response:
            return {
                "success": True,
                "response": response.payload,
                "processing_time": response.payload.get("processing_time", 0),
                "agent_id": agent_id
            }
        else:
            raise HTTPException(status_code=408, detail="Request timeout")
            
    except Exception as e:
        if performance_collector:
            background_tasks.add_task(
                performance_collector.record_request_end,
                agent_id, request_id, success=False
            )
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/workflows/execute", tags=["Workflows"])
async def execute_workflow(
    request: WorkflowRequest,
    background_tasks: BackgroundTasks,
    user=Depends(get_current_user),
    _=Depends(rate_limiter)
):
    """Execute a workflow."""
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Orchestrator not available")
        
    try:
        result = await orchestrator.execute_workflow(
            workflow_name=request.workflow_name,
            data=request.data,
            timeout=request.timeout
        )
        
        return {
            "success": True,
            "workflow_id": result.workflow_id,
            "status": result.status.value,
            "results": result.results,
            "metrics": result.metrics,
            "errors": result.errors
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/llm/generate", tags=["LLM"])
async def generate_llm_response(
    request: LLMRequest,
    background_tasks: BackgroundTasks,
    user=Depends(get_current_user),
    _=Depends(rate_limiter)
):
    """Generate response using LLM interface."""
    if not llm_interface:
        raise HTTPException(status_code=503, detail="LLM interface not available")
        
    try:
        from llm_integrations.providers.base_provider import LLMRequest as BaseLLMRequest
        
        # Convert to internal request format
        llm_request = BaseLLMRequest(
            prompt=request.prompt,
            messages=request.messages or [],
            model=request.model,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            stream=request.stream
        )
        
        # Generate response
        response = await llm_interface.generate(
            llm_request,
            preferred_provider=request.preferred_provider
        )
        
        # Record cost
        if cost_tracker:
            background_tasks.add_task(
                cost_tracker.record_usage,
                agent_id="api",
                model_name=response.model,
                input_tokens=response.token_usage.prompt_tokens,
                output_tokens=response.token_usage.completion_tokens,
                request_id=response.request_id,
                success=True,
                cached=response.cached
            )
            
        return {
            "success": True,
            "content": response.content,
            "model": response.model,
            "provider": response.provider,
            "token_usage": {
                "prompt_tokens": response.token_usage.prompt_tokens,
                "completion_tokens": response.token_usage.completion_tokens,
                "total_tokens": response.token_usage.total_tokens
            },
            "response_time": response.response_time,
            "cached": response.cached
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/agents", tags=["Agents"])
async def list_agents(user=Depends(get_current_user)):
    """List all registered agents."""
    if not orchestrator:
        raise HTTPException(status_code=503, detail="Orchestrator not available")
        
    try:
        metrics = await orchestrator.get_metrics()
        agent_metrics = metrics.get("agent_metrics", {})
        
        agents = []
        for agent_id, agent_metric in agent_metrics.items():
            agents.append({
                "agent_id": agent_id,
                "messages_processed": agent_metric.get("messages_processed", 0),
                "errors": agent_metric.get("errors", 0),
                "total_processing_time": agent_metric.get("total_processing_time", 0)
            })
            
        return {"agents": agents}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", tags=["LLM"])
async def list_models(user=Depends(get_current_user)):
    """List all available models."""
    if not llm_interface:
        raise HTTPException(status_code=503, detail="LLM interface not available")
        
    try:
        models = llm_interface.get_available_models()
        return {
            "models": [
                {
                    "name": model.name,
                    "provider": model.provider,
                    "type": model.model_type.value,
                    "max_context_length": model.max_context_length,
                    "input_cost_per_1k_tokens": model.input_cost_per_1k_tokens,
                    "output_cost_per_1k_tokens": model.output_cost_per_1k_tokens,
                    "supports_streaming": model.supports_streaming,
                    "supports_functions": model.supports_functions,
                    "description": model.description
                }
                for model in models
            ]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/performance", tags=["Monitoring"])
async def get_performance_metrics(user=Depends(get_current_user)):
    """Get performance metrics."""
    if not performance_collector:
        raise HTTPException(status_code=503, detail="Performance collector not available")
        
    try:
        summary = performance_collector.get_performance_summary()
        return summary
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/cost", tags=["Monitoring"])
async def get_cost_metrics(user=Depends(get_current_user)):
    """Get cost metrics."""
    if not cost_tracker:
        raise HTTPException(status_code=503, detail="Cost tracker not available")
        
    try:
        summary = cost_tracker.get_cost_summary()
        return summary
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "success": False,
            "error": exc.detail,
            "status_code": exc.status_code,
            "timestamp": time.time()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Internal server error",
            "status_code": 500,
            "timestamp": time.time()
        }
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )