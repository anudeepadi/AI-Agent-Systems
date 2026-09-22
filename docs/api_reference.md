> Prototype reference: deployment and runtime claims in this older design note are not verified service guarantees. See the root README for the current packaging/import limits; example metrics are not production measurements.

# API Reference

## Overview

The AI Agent Examples API provides comprehensive endpoints for managing agents, executing workflows, monitoring performance, and accessing evaluation metrics. All endpoints follow RESTful conventions and return JSON responses.

**Base URL:** `http://localhost:8000` (development) or your deployed endpoint

**Authentication:** Bearer token (JWT) required for all endpoints except health checks

**Content-Type:** `application/json`

## Authentication

### Obtain Access Token

**POST** `/auth/token`

Request an access token using your API credentials.

**Request:**
```json
{
  "username": "your_username",
  "password": "your_password"
}
```

**Response:**
```json
{
  "access_token": "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9...",
  "token_type": "bearer",
  "expires_in": 86400
}
```

**Usage:**
```bash
curl -H "Authorization: Bearer YOUR_TOKEN" \
     -X GET http://localhost:8000/agents
```

## Agent Management

### List Agents

**GET** `/agents`

Retrieve a list of all registered agents.

**Response:**
```json
{
  "agents": [
    {
      "agent_id": "financial_analysis_agent",
      "status": "idle",
      "capabilities": [
        "market_data_analysis",
        "technical_analysis",
        "signal_generation"
      ],
      "metrics": {
        "messages_processed": 157,
        "total_processing_time": 234.5,
        "errors": 2
      },
      "last_seen": "2023-12-15T10:30:00Z"
    }
  ],
  "total_count": 4,
  "active_count": 3
}
```

### Get Agent Details

**GET** `/agents/{agent_id}`

Retrieve detailed information about a specific agent.

**Parameters:**
- `agent_id` (string): Unique identifier for the agent

**Response:**
```json
{
  "agent_id": "financial_analysis_agent",
  "status": "idle",
  "capabilities": [
    "market_data_analysis",
    "technical_analysis",
    "signal_generation"
  ],
  "metrics": {
    "messages_processed": 157,
    "total_processing_time": 234.5,
    "errors": 2,
    "average_response_time": 1.49,
    "success_rate": 0.987
  },
  "health": {
    "healthy": true,
    "last_health_check": "2023-12-15T10:35:00Z",
    "uptime_seconds": 86400
  },
  "configuration": {
    "timeout": 30,
    "max_retries": 3,
    "rate_limit": 100
  }
}
```

### Agent Health Check

**GET** `/agents/{agent_id}/health`

Check the health status of a specific agent.

**Response:**
```json
{
  "healthy": true,
  "status": "idle",
  "response_time_ms": 45,
  "last_error": null,
  "uptime_seconds": 86400,
  "memory_usage_mb": 128.5
}
```

## Workflow Management

### Execute Workflow

**POST** `/workflows/execute`

Execute a predefined workflow with specified parameters.

**Request:**
```json
{
  "workflow_name": "financial_analysis_workflow",
  "parameters": {
    "symbol": "AAPL",
    "timeframe": "1M",
    "include_fundamentals": true,
    "risk_tolerance": "medium"
  },
  "priority": "high",
  "timeout": 120
}
```

**Response:**
```json
{
  "workflow_id": "wf_abc123def456",
  "status": "running",
  "created_at": "2023-12-15T10:30:00Z",
  "estimated_completion": "2023-12-15T10:32:00Z",
  "progress": {
    "completed_steps": 0,
    "total_steps": 4,
    "current_step": "data_collection"
  }
}
```

### Get Workflow Status

**GET** `/workflows/{workflow_id}`

Retrieve the current status and results of a workflow execution.

**Response:**
```json
{
  "workflow_id": "wf_abc123def456",
  "status": "completed",
  "created_at": "2023-12-15T10:30:00Z",
  "completed_at": "2023-12-15T10:31:45Z",
  "execution_time_seconds": 105.3,
  "results": {
    "recommendation": {
      "action": "buy",
      "confidence": 0.85,
      "target_price": 185.50,
      "stop_loss": 175.00
    },
    "analysis": {
      "technical_score": 0.78,
      "fundamental_score": 0.82,
      "sentiment_score": 0.71
    }
  },
  "metadata": {
    "agents_involved": ["research_agent", "analysis_agent"],
    "total_cost": 0.025,
    "cache_hits": 3
  }
}
```

### List Workflows

**GET** `/workflows`

Retrieve a list of workflow executions with optional filtering.

**Query Parameters:**
- `status` (string, optional): Filter by status (running, completed, failed)
- `limit` (integer, optional): Maximum number of results (default: 50)
- `offset` (integer, optional): Pagination offset (default: 0)
- `start_date` (string, optional): Filter workflows created after this date
- `end_date` (string, optional): Filter workflows created before this date

**Response:**
```json
{
  "workflows": [
    {
      "workflow_id": "wf_abc123def456",
      "workflow_name": "financial_analysis_workflow",
      "status": "completed",
      "created_at": "2023-12-15T10:30:00Z",
      "execution_time_seconds": 105.3,
      "cost": 0.025
    }
  ],
  "pagination": {
    "total": 127,
    "limit": 50,
    "offset": 0,
    "has_more": true
  }
}
```

### Cancel Workflow

**DELETE** `/workflows/{workflow_id}`

Cancel a running workflow execution.

**Response:**
```json
{
  "workflow_id": "wf_abc123def456",
  "status": "cancelled",
  "cancelled_at": "2023-12-15T10:31:00Z",
  "message": "Workflow cancelled successfully"
}
```

## Message Handling

### Send Message to Agent

**POST** `/agents/{agent_id}/message`

Send a direct message to a specific agent.

**Request:**
```json
{
  "message_type": "analyze_stock",
  "payload": {
    "symbol": "GOOGL",
    "timeframe": "1D",
    "include_technical": true
  },
  "priority": "normal",
  "timeout": 60
}
```

**Response:**
```json
{
  "message_id": "msg_xyz789abc123",
  "status": "sent",
  "correlation_id": "corr_123456789",
  "timestamp": "2023-12-15T10:30:00Z"
}
```

### Get Message Response

**GET** `/messages/{message_id}/response`

Retrieve the response for a previously sent message.

**Response:**
```json
{
  "message_id": "msg_xyz789abc123",
  "response_received": true,
  "response_data": {
    "result": {
      "symbol": "GOOGL",
      "current_price": 135.45,
      "recommendation": {
        "action": "hold",
        "confidence": 0.73
      }
    },
    "processing_time": 2.34,
    "agent_confidence": 0.88
  },
  "timestamp": "2023-12-15T10:30:15Z"
}
```

## Performance Metrics

### Get System Metrics

**GET** `/metrics/system`

Retrieve overall system performance metrics.

**Query Parameters:**
- `timeframe` (string, optional): Time period (1h, 24h, 7d, 30d) - default: 24h
- `granularity` (string, optional): Data granularity (minute, hour, day) - default: hour

**Response:**
```json
{
  "timeframe": "24h",
  "metrics": {
    "total_requests": 15420,
    "successful_requests": 15201,
    "failed_requests": 219,
    "success_rate": 0.9858,
    "average_response_time": 1.23,
    "p95_response_time": 3.45,
    "p99_response_time": 8.91,
    "throughput_per_minute": 641.25,
    "active_agents": 4,
    "active_workflows": 23
  },
  "time_series": [
    {
      "timestamp": "2023-12-15T09:00:00Z",
      "requests": 523,
      "avg_response_time": 1.15,
      "error_rate": 0.012
    }
  ]
}
```

### Get Agent Metrics

**GET** `/metrics/agents/{agent_id}`

Retrieve performance metrics for a specific agent.

**Response:**
```json
{
  "agent_id": "financial_analysis_agent",
  "timeframe": "24h",
  "metrics": {
    "messages_processed": 342,
    "total_processing_time": 421.7,
    "average_processing_time": 1.23,
    "error_count": 3,
    "error_rate": 0.0088,
    "cache_hit_rate": 0.65,
    "cost_total": 1.25,
    "cost_per_message": 0.0037
  },
  "performance_trends": {
    "processing_time_trend": "stable",
    "error_rate_trend": "decreasing",
    "throughput_trend": "increasing"
  }
}
```

### Get Cost Analytics

**GET** `/metrics/costs`

Retrieve cost analytics across all LLM providers and agents.

**Query Parameters:**
- `timeframe` (string, optional): Time period for analysis
- `group_by` (string, optional): Group results by (agent, provider, workflow)

**Response:**
```json
{
  "timeframe": "7d",
  "total_cost": 127.45,
  "cost_breakdown": {
    "by_provider": {
      "openai": 78.23,
      "anthropic": 32.15,
      "google": 17.07
    },
    "by_agent": {
      "financial_analysis_agent": 45.67,
      "research_agent": 31.23,
      "trading_agent": 28.91,
      "validator_agent": 21.64
    }
  },
  "cost_trends": [
    {
      "date": "2023-12-14",
      "total_cost": 18.23,
      "request_count": 1247
    }
  ],
  "budget_status": {
    "daily_budget": 50.00,
    "used_today": 18.23,
    "remaining": 31.77,
    "projected_monthly": 547.15
  }
}
```

## Quality Metrics

### Get Quality Scores

**GET** `/metrics/quality`

Retrieve quality assessment metrics for agent outputs.

**Response:**
```json
{
  "overall_quality_score": 0.87,
  "quality_breakdown": {
    "accuracy": 0.91,
    "relevance": 0.88,
    "completeness": 0.85,
    "timeliness": 0.93
  },
  "agent_quality_scores": {
    "financial_analysis_agent": {
      "overall": 0.89,
      "accuracy": 0.92,
      "user_satisfaction": 4.3
    }
  },
  "recent_feedback": [
    {
      "timestamp": "2023-12-15T10:15:00Z",
      "rating": 5,
      "feedback": "Excellent analysis with clear recommendations",
      "agent_id": "financial_analysis_agent"
    }
  ]
}
```

### Submit Quality Feedback

**POST** `/metrics/quality/feedback`

Submit quality feedback for an agent response.

**Request:**
```json
{
  "workflow_id": "wf_abc123def456",
  "agent_id": "financial_analysis_agent",
  "rating": 4,
  "feedback": "Good analysis but could include more context",
  "categories": {
    "accuracy": 5,
    "relevance": 4,
    "completeness": 3
  }
}
```

**Response:**
```json
{
  "feedback_id": "fb_def456ghi789",
  "status": "recorded",
  "timestamp": "2023-12-15T10:30:00Z"
}
```

## Configuration Management

### Get System Configuration

**GET** `/config`

Retrieve current system configuration.

**Response:**
```json
{
  "agent_config": {
    "default_timeout": 30,
    "max_retries": 3,
    "rate_limits": {
      "requests_per_minute": 100,
      "tokens_per_minute": 90000
    }
  },
  "llm_config": {
    "default_provider": "openai",
    "routing_strategy": "cost_optimized",
    "cache_enabled": true,
    "cache_ttl": 3600
  },
  "monitoring_config": {
    "metrics_retention_days": 30,
    "alert_thresholds": {
      "error_rate": 0.05,
      "response_time_p95": 5.0
    }
  }
}
```

### Update Configuration

**PUT** `/config/{section}`

Update specific configuration section.

**Request:**
```json
{
  "default_timeout": 45,
  "max_retries": 5,
  "rate_limits": {
    "requests_per_minute": 150,
    "tokens_per_minute": 120000
  }
}
```

**Response:**
```json
{
  "status": "updated",
  "section": "agent_config",
  "updated_at": "2023-12-15T10:30:00Z"
}
```

## Health and Status

### System Health Check

**GET** `/health`

Check overall system health status.

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2023-12-15T10:30:00Z",
  "components": {
    "database": {
      "status": "healthy",
      "response_time_ms": 12
    },
    "redis": {
      "status": "healthy",
      "response_time_ms": 3
    },
    "agents": {
      "status": "healthy",
      "active_count": 4,
      "total_count": 4
    }
  },
  "uptime_seconds": 86400,
  "version": "1.0.0"
}
```

### System Status

**GET** `/status`

Get detailed system status and statistics.

**Response:**
```json
{
  "system_info": {
    "version": "1.0.0",
    "environment": "production",
    "uptime_seconds": 86400,
    "memory_usage_mb": 512.3,
    "cpu_usage_percent": 23.4
  },
  "agent_status": {
    "total_agents": 4,
    "active_agents": 4,
    "idle_agents": 3,
    "busy_agents": 1
  },
  "workflow_status": {
    "active_workflows": 23,
    "completed_today": 156,
    "failed_today": 3
  },
  "performance_summary": {
    "requests_per_minute": 127.3,
    "average_response_time": 1.23,
    "error_rate": 0.012
  }
}
```

## Error Handling

All API endpoints return structured error responses with appropriate HTTP status codes:

**Error Response Format:**
```json
{
  "error": {
    "code": "AGENT_NOT_FOUND",
    "message": "Agent with ID 'invalid_agent' not found",
    "details": {
      "agent_id": "invalid_agent",
      "suggestion": "Check available agents using GET /agents"
    },
    "timestamp": "2023-12-15T10:30:00Z",
    "request_id": "req_abc123def456"
  }
}
```

**Common Error Codes:**
- `400` - Bad Request (invalid parameters)
- `401` - Unauthorized (missing or invalid token)
- `403` - Forbidden (insufficient permissions)
- `404` - Not Found (resource doesn't exist)
- `429` - Too Many Requests (rate limit exceeded)
- `500` - Internal Server Error (system error)
- `503` - Service Unavailable (system maintenance)

## Rate Limiting

The API implements rate limiting to ensure fair usage:

- **Default Limits:** 100 requests per minute per API key
- **Token Limits:** 90,000 tokens per minute per API key
- **Headers:** Rate limit information is included in response headers:
  - `X-RateLimit-Limit`: Request limit per window
  - `X-RateLimit-Remaining`: Remaining requests in current window
  - `X-RateLimit-Reset`: Time when current window resets

## Webhooks

Configure webhooks to receive real-time notifications:

**POST** `/webhooks/configure`

```json
{
  "url": "https://your-app.com/webhook",
  "events": ["workflow.completed", "agent.error", "system.alert"],
  "secret": "your_webhook_secret"
}
```

**Webhook Payload Example:**
```json
{
  "event": "workflow.completed",
  "timestamp": "2023-12-15T10:30:00Z",
  "data": {
    "workflow_id": "wf_abc123def456",
    "status": "completed",
    "execution_time": 105.3,
    "cost": 0.025
  },
  "signature": "sha256=..."
}
```

This API reference provides comprehensive documentation for integrating with the AI Agent Examples platform. For additional support or questions, please refer to the examples directory or contact our support team.