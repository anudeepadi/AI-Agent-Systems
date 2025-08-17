"""
Cost Metrics - Comprehensive cost tracking and optimization for AI agents.

This module provides detailed cost analysis including token usage, API costs,
compute resources, and cost optimization strategies for multi-model environments.
"""

import time
import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
import json
import sqlite3

logger = logging.getLogger(__name__)


@dataclass
class ModelPricing:
    """Pricing information for a model."""
    model_name: str
    provider: str
    input_cost_per_1k_tokens: float
    output_cost_per_1k_tokens: float
    request_cost: float = 0.0  # Base cost per request
    context_limit: int = 4096
    supports_streaming: bool = True


@dataclass
class UsageRecord:
    """Single usage record for cost tracking."""
    timestamp: float
    agent_id: str
    model_name: str
    provider: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost: float
    request_id: str
    success: bool = True
    cached: bool = False
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class CostBreakdown:
    """Detailed cost breakdown."""
    total_cost: float = 0.0
    input_token_cost: float = 0.0
    output_token_cost: float = 0.0
    request_cost: float = 0.0
    compute_cost: float = 0.0
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    request_count: int = 0


@dataclass
class AgentCostMetrics:
    """Comprehensive cost metrics for an agent."""
    agent_id: str
    total_cost: float = 0.0
    cost_per_request: float = 0.0
    cost_per_token: float = 0.0
    cost_per_hour: float = 0.0
    token_efficiency: float = 0.0  # Output tokens / Input tokens
    cache_hit_rate: float = 0.0
    cost_breakdown: CostBreakdown = field(default_factory=CostBreakdown)
    model_usage: Dict[str, CostBreakdown] = field(default_factory=dict)
    hourly_costs: List[float] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)


class CostTracker:
    """
    Tracks and analyzes costs for AI agent operations.
    
    Features:
    - Multi-model cost tracking
    - Real-time cost monitoring
    - Cost optimization recommendations
    - Budget management
    - Cost forecasting
    - Provider comparison
    """
    
    def __init__(
        self,
        db_path: str = "cost_metrics.db",
        enable_persistence: bool = True,
        daily_budget: float = 1000.0
    ):
        """
        Initialize cost tracker.
        
        Args:
            db_path: SQLite database path for persistence
            enable_persistence: Enable cost data persistence
            daily_budget: Daily cost budget in USD
        """
        self.db_path = db_path
        self.enable_persistence = enable_persistence
        self.daily_budget = daily_budget
        
        # Model pricing database
        self.model_pricing: Dict[str, ModelPricing] = {}
        self._load_default_pricing()
        
        # Usage tracking
        self.usage_records: List[UsageRecord] = []
        self.agent_costs: Dict[str, AgentCostMetrics] = {}
        self.hourly_costs: Dict[str, float] = defaultdict(float)  # hour -> cost
        
        # Budget tracking
        self.budget_alerts: List[Dict[str, Any]] = []
        self.cost_limits: Dict[str, float] = {}  # agent_id -> limit
        
        # Database connection
        self.db_connection: Optional[sqlite3.Connection] = None
        
        if self.enable_persistence:
            self._init_database()
            
    def _init_database(self) -> None:
        """Initialize SQLite database for cost storage."""
        try:
            self.db_connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False
            )
            
            # Create tables
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS usage_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    agent_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    cost REAL NOT NULL,
                    request_id TEXT NOT NULL,
                    success BOOLEAN NOT NULL,
                    cached BOOLEAN NOT NULL,
                    labels TEXT,
                    INDEX(timestamp),
                    INDEX(agent_id),
                    INDEX(model_name)
                )
            """)
            
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS cost_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    agent_id TEXT NOT NULL,
                    period TEXT NOT NULL,
                    total_cost REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    request_count INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    INDEX(timestamp),
                    INDEX(agent_id),
                    INDEX(period)
                )
            """)
            
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS budget_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    alert_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    agent_id TEXT,
                    cost_amount REAL,
                    resolved BOOLEAN DEFAULT FALSE
                )
            """)
            
            self.db_connection.commit()
            logger.info(f"Initialized cost database: {self.db_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize cost database: {e}")
            self.enable_persistence = False
            
    def _load_default_pricing(self) -> None:
        """Load default pricing for popular models."""
        # OpenAI pricing (as of 2024)
        self.model_pricing.update({
            "gpt-4": ModelPricing(
                model_name="gpt-4",
                provider="openai",
                input_cost_per_1k_tokens=0.03,
                output_cost_per_1k_tokens=0.06,
                context_limit=8192
            ),
            "gpt-4-turbo": ModelPricing(
                model_name="gpt-4-turbo",
                provider="openai",
                input_cost_per_1k_tokens=0.01,
                output_cost_per_1k_tokens=0.03,
                context_limit=128000
            ),
            "gpt-3.5-turbo": ModelPricing(
                model_name="gpt-3.5-turbo",
                provider="openai",
                input_cost_per_1k_tokens=0.0015,
                output_cost_per_1k_tokens=0.002,
                context_limit=16384
            ),
            # Anthropic pricing
            "claude-3-opus": ModelPricing(
                model_name="claude-3-opus",
                provider="anthropic",
                input_cost_per_1k_tokens=0.015,
                output_cost_per_1k_tokens=0.075,
                context_limit=200000
            ),
            "claude-3-sonnet": ModelPricing(
                model_name="claude-3-sonnet",
                provider="anthropic",
                input_cost_per_1k_tokens=0.003,
                output_cost_per_1k_tokens=0.015,
                context_limit=200000
            ),
            "claude-3-haiku": ModelPricing(
                model_name="claude-3-haiku",
                provider="anthropic",
                input_cost_per_1k_tokens=0.00025,
                output_cost_per_1k_tokens=0.00125,
                context_limit=200000
            ),
            # Google pricing
            "gemini-pro": ModelPricing(
                model_name="gemini-pro",
                provider="google",
                input_cost_per_1k_tokens=0.0005,
                output_cost_per_1k_tokens=0.0015,
                context_limit=32768
            ),
            # Local/free models
            "llama-2-7b": ModelPricing(
                model_name="llama-2-7b",
                provider="local",
                input_cost_per_1k_tokens=0.0,
                output_cost_per_1k_tokens=0.0,
                context_limit=4096
            )
        })
        
    def record_usage(
        self,
        agent_id: str,
        model_name: str,
        input_tokens: int,
        output_tokens: int,
        request_id: str,
        success: bool = True,
        cached: bool = False,
        labels: Optional[Dict[str, str]] = None
    ) -> float:
        """
        Record usage and calculate cost.
        
        Args:
            agent_id: Agent identifier
            model_name: Model used
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            request_id: Request identifier
            success: Whether request was successful
            cached: Whether result was cached
            labels: Additional labels
            
        Returns:
            Calculated cost for this usage
        """
        timestamp = time.time()
        total_tokens = input_tokens + output_tokens
        
        # Calculate cost
        cost = self.calculate_cost(
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens
        )
        
        # Reduce cost for cached results
        if cached:
            cost *= 0.1  # 10% cost for cached results
            
        # Create usage record
        provider = self.get_model_provider(model_name)
        record = UsageRecord(
            timestamp=timestamp,
            agent_id=agent_id,
            model_name=model_name,
            provider=provider,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost=cost,
            request_id=request_id,
            success=success,
            cached=cached,
            labels=labels or {}
        )
        
        # Store record
        self.usage_records.append(record)
        
        # Update agent metrics
        self._update_agent_metrics(record)
        
        # Check budget alerts
        self._check_budget_alerts(agent_id, cost)
        
        # Persist to database
        if self.enable_persistence:
            self._persist_usage_record(record)
            
        logger.debug(f"Recorded usage: {agent_id} - ${cost:.4f} ({total_tokens} tokens)")
        
        return cost
        
    def calculate_cost(
        self,
        model_name: str,
        input_tokens: int,
        output_tokens: int
    ) -> float:
        """
        Calculate cost for token usage.
        
        Args:
            model_name: Model name
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            
        Returns:
            Total cost in USD
        """
        if model_name not in self.model_pricing:
            logger.warning(f"Unknown model pricing: {model_name}")
            # Use average pricing as fallback
            input_cost = (input_tokens / 1000) * 0.01
            output_cost = (output_tokens / 1000) * 0.02
            return input_cost + output_cost
            
        pricing = self.model_pricing[model_name]
        
        input_cost = (input_tokens / 1000) * pricing.input_cost_per_1k_tokens
        output_cost = (output_tokens / 1000) * pricing.output_cost_per_1k_tokens
        request_cost = pricing.request_cost
        
        return input_cost + output_cost + request_cost
        
    def get_agent_metrics(self, agent_id: str) -> AgentCostMetrics:
        """Get cost metrics for a specific agent."""
        if agent_id not in self.agent_costs:
            self.agent_costs[agent_id] = AgentCostMetrics(agent_id=agent_id)
            
        # Recalculate metrics from usage records
        self._recalculate_agent_metrics(agent_id)
        
        return self.agent_costs[agent_id]
        
    def get_all_metrics(self) -> Dict[str, AgentCostMetrics]:
        """Get cost metrics for all agents."""
        all_agent_ids = set(record.agent_id for record in self.usage_records)
        
        return {
            agent_id: self.get_agent_metrics(agent_id)
            for agent_id in all_agent_ids
        }
        
    def get_cost_summary(
        self,
        time_window: int = 86400,  # 24 hours
        group_by: str = "agent"
    ) -> Dict[str, Any]:
        """
        Get cost summary for specified time window.
        
        Args:
            time_window: Time window in seconds
            group_by: Grouping method (agent, model, provider, hour)
            
        Returns:
            Cost summary
        """
        current_time = time.time()
        start_time = current_time - time_window
        
        # Filter records by time window
        recent_records = [
            record for record in self.usage_records
            if record.timestamp >= start_time
        ]
        
        summary = {
            "time_window": time_window,
            "start_time": start_time,
            "end_time": current_time,
            "total_cost": sum(record.cost for record in recent_records),
            "total_tokens": sum(record.total_tokens for record in recent_records),
            "total_requests": len(recent_records),
            "average_cost_per_request": 0.0,
            "average_cost_per_token": 0.0,
            "breakdown": {}
        }
        
        if recent_records:
            summary["average_cost_per_request"] = summary["total_cost"] / len(recent_records)
            
        if summary["total_tokens"] > 0:
            summary["average_cost_per_token"] = summary["total_cost"] / summary["total_tokens"]
            
        # Group by specified field
        if group_by == "agent":
            breakdown = defaultdict(lambda: {"cost": 0.0, "tokens": 0, "requests": 0})
            for record in recent_records:
                breakdown[record.agent_id]["cost"] += record.cost
                breakdown[record.agent_id]["tokens"] += record.total_tokens
                breakdown[record.agent_id]["requests"] += 1
                
        elif group_by == "model":
            breakdown = defaultdict(lambda: {"cost": 0.0, "tokens": 0, "requests": 0})
            for record in recent_records:
                breakdown[record.model_name]["cost"] += record.cost
                breakdown[record.model_name]["tokens"] += record.total_tokens
                breakdown[record.model_name]["requests"] += 1
                
        elif group_by == "provider":
            breakdown = defaultdict(lambda: {"cost": 0.0, "tokens": 0, "requests": 0})
            for record in recent_records:
                breakdown[record.provider]["cost"] += record.cost
                breakdown[record.provider]["tokens"] += record.total_tokens
                breakdown[record.provider]["requests"] += 1
                
        elif group_by == "hour":
            breakdown = defaultdict(lambda: {"cost": 0.0, "tokens": 0, "requests": 0})
            for record in recent_records:
                hour = datetime.fromtimestamp(record.timestamp).strftime("%Y-%m-%d %H:00")
                breakdown[hour]["cost"] += record.cost
                breakdown[hour]["tokens"] += record.total_tokens
                breakdown[hour]["requests"] += 1
                
        summary["breakdown"] = dict(breakdown)
        
        return summary
        
    def get_cost_optimization_recommendations(self) -> List[Dict[str, Any]]:
        """Get cost optimization recommendations."""
        recommendations = []
        all_metrics = self.get_all_metrics()
        
        # Analyze usage patterns
        for agent_id, metrics in all_metrics.items():
            # High cost per token
            if metrics.cost_per_token > 0.05:  # 5 cents per token
                recommendations.append({
                    "type": "high_cost_per_token",
                    "agent_id": agent_id,
                    "severity": "high",
                    "message": f"Agent {agent_id} has high cost per token (${metrics.cost_per_token:.4f})",
                    "recommendation": "Consider using a smaller/cheaper model for this agent",
                    "potential_savings": metrics.total_cost * 0.5  # Estimate 50% savings
                })
                
            # Low token efficiency
            if metrics.token_efficiency < 0.5:  # Less than 50% output ratio
                recommendations.append({
                    "type": "low_token_efficiency",
                    "agent_id": agent_id,
                    "severity": "medium",
                    "message": f"Agent {agent_id} has low token efficiency ({metrics.token_efficiency:.1%})",
                    "recommendation": "Optimize prompts to reduce input tokens or increase output utility",
                    "potential_savings": metrics.total_cost * 0.2
                })
                
            # Low cache hit rate
            if metrics.cache_hit_rate < 0.1:  # Less than 10% cache hits
                recommendations.append({
                    "type": "low_cache_usage",
                    "agent_id": agent_id,
                    "severity": "medium",
                    "message": f"Agent {agent_id} has low cache hit rate ({metrics.cache_hit_rate:.1%})",
                    "recommendation": "Implement caching for repeated queries to reduce costs",
                    "potential_savings": metrics.total_cost * 0.3
                })
                
        # Model usage analysis
        model_costs = defaultdict(float)
        for record in self.usage_records:
            model_costs[record.model_name] += record.cost
            
        # Suggest model alternatives
        for model_name, total_cost in model_costs.items():
            if model_name in self.model_pricing:
                current_pricing = self.model_pricing[model_name]
                
                # Find cheaper alternatives
                alternatives = [
                    (name, pricing) for name, pricing in self.model_pricing.items()
                    if (pricing.input_cost_per_1k_tokens < current_pricing.input_cost_per_1k_tokens and
                        pricing.provider != current_pricing.provider)
                ]
                
                if alternatives:
                    cheapest = min(alternatives, key=lambda x: x[1].input_cost_per_1k_tokens)
                    potential_savings = total_cost * 0.6  # Estimate savings
                    
                    recommendations.append({
                        "type": "model_alternative",
                        "model_name": model_name,
                        "severity": "low",
                        "message": f"Consider cheaper alternative to {model_name}",
                        "recommendation": f"Switch to {cheapest[0]} for potential cost savings",
                        "potential_savings": potential_savings,
                        "alternative_model": cheapest[0]
                    })
                    
        # Budget analysis
        total_daily_cost = self.get_daily_cost()
        if total_daily_cost > self.daily_budget * 0.8:  # 80% of budget
            recommendations.append({
                "type": "budget_warning",
                "severity": "high",
                "message": f"Daily costs (${total_daily_cost:.2f}) approaching budget (${self.daily_budget:.2f})",
                "recommendation": "Review usage patterns and consider cost reduction measures",
                "potential_savings": total_daily_cost - self.daily_budget
            })
            
        return sorted(recommendations, key=lambda x: x.get("potential_savings", 0), reverse=True)
        
    def get_daily_cost(self, date: Optional[datetime] = None) -> float:
        """Get total cost for a specific day."""
        if date is None:
            date = datetime.now()
            
        start_of_day = date.replace(hour=0, minute=0, second=0, microsecond=0)
        end_of_day = start_of_day + timedelta(days=1)
        
        start_timestamp = start_of_day.timestamp()
        end_timestamp = end_of_day.timestamp()
        
        daily_cost = sum(
            record.cost for record in self.usage_records
            if start_timestamp <= record.timestamp < end_timestamp
        )
        
        return daily_cost
        
    def get_model_comparison(self) -> Dict[str, Dict[str, Any]]:
        """Compare costs and performance across models."""
        model_stats = defaultdict(lambda: {
            "total_cost": 0.0,
            "total_tokens": 0,
            "total_requests": 0,
            "avg_cost_per_token": 0.0,
            "avg_cost_per_request": 0.0,
            "success_rate": 0.0,
            "usage_count": 0
        })
        
        # Aggregate stats by model
        for record in self.usage_records:
            stats = model_stats[record.model_name]
            stats["total_cost"] += record.cost
            stats["total_tokens"] += record.total_tokens
            stats["total_requests"] += 1
            stats["usage_count"] += 1
            
            if record.success:
                stats["success_rate"] += 1
                
        # Calculate averages
        for model_name, stats in model_stats.items():
            if stats["total_tokens"] > 0:
                stats["avg_cost_per_token"] = stats["total_cost"] / stats["total_tokens"]
            if stats["total_requests"] > 0:
                stats["avg_cost_per_request"] = stats["total_cost"] / stats["total_requests"]
                stats["success_rate"] = stats["success_rate"] / stats["total_requests"]
                
        return dict(model_stats)
        
    def set_cost_limit(self, agent_id: str, daily_limit: float) -> None:
        """Set daily cost limit for an agent."""
        self.cost_limits[agent_id] = daily_limit
        logger.info(f"Set cost limit for {agent_id}: ${daily_limit:.2f}/day")
        
    def get_model_provider(self, model_name: str) -> str:
        """Get provider for a model."""
        if model_name in self.model_pricing:
            return self.model_pricing[model_name].provider
        return "unknown"
        
    def add_model_pricing(self, pricing: ModelPricing) -> None:
        """Add or update model pricing."""
        self.model_pricing[pricing.model_name] = pricing
        logger.info(f"Added pricing for {pricing.model_name}: ${pricing.input_cost_per_1k_tokens}/1k input tokens")
        
    def _update_agent_metrics(self, record: UsageRecord) -> None:
        """Update agent metrics with new usage record."""
        if record.agent_id not in self.agent_costs:
            self.agent_costs[record.agent_id] = AgentCostMetrics(agent_id=record.agent_id)
            
        metrics = self.agent_costs[record.agent_id]
        
        # Update totals
        metrics.total_cost += record.cost
        metrics.cost_breakdown.total_cost += record.cost
        metrics.cost_breakdown.total_tokens += record.total_tokens
        metrics.cost_breakdown.input_tokens += record.input_tokens
        metrics.cost_breakdown.output_tokens += record.output_tokens
        metrics.cost_breakdown.request_count += 1
        
        # Update model-specific breakdown
        if record.model_name not in metrics.model_usage:
            metrics.model_usage[record.model_name] = CostBreakdown()
            
        model_breakdown = metrics.model_usage[record.model_name]
        model_breakdown.total_cost += record.cost
        model_breakdown.total_tokens += record.total_tokens
        model_breakdown.input_tokens += record.input_tokens
        model_breakdown.output_tokens += record.output_tokens
        model_breakdown.request_count += 1
        
        metrics.last_updated = time.time()
        
    def _recalculate_agent_metrics(self, agent_id: str) -> None:
        """Recalculate all metrics for an agent."""
        agent_records = [r for r in self.usage_records if r.agent_id == agent_id]
        
        if not agent_records:
            return
            
        metrics = self.agent_costs[agent_id]
        
        # Reset metrics
        total_cost = sum(r.cost for r in agent_records)
        total_tokens = sum(r.total_tokens for r in agent_records)
        total_requests = len(agent_records)
        successful_requests = sum(1 for r in agent_records if r.success)
        cached_requests = sum(1 for r in agent_records if r.cached)
        
        # Calculate derived metrics
        metrics.cost_per_request = total_cost / total_requests if total_requests > 0 else 0
        metrics.cost_per_token = total_cost / total_tokens if total_tokens > 0 else 0
        
        # Token efficiency (output/input ratio)
        total_input = sum(r.input_tokens for r in agent_records)
        total_output = sum(r.output_tokens for r in agent_records)
        metrics.token_efficiency = total_output / total_input if total_input > 0 else 0
        
        # Cache hit rate
        metrics.cache_hit_rate = cached_requests / total_requests if total_requests > 0 else 0
        
        # Calculate hourly cost (last 24 hours)
        current_time = time.time()
        recent_records = [
            r for r in agent_records
            if r.timestamp >= current_time - 86400
        ]
        
        if recent_records:
            hourly_cost = sum(r.cost for r in recent_records) / 24
            metrics.cost_per_hour = hourly_cost
            
    def _check_budget_alerts(self, agent_id: str, cost: float) -> None:
        """Check if budget alerts should be triggered."""
        current_time = time.time()
        
        # Check agent-specific limits
        if agent_id in self.cost_limits:
            daily_cost = self.get_daily_cost()
            limit = self.cost_limits[agent_id]
            
            if daily_cost > limit:
                alert = {
                    "timestamp": current_time,
                    "type": "agent_limit_exceeded",
                    "agent_id": agent_id,
                    "message": f"Agent {agent_id} exceeded daily limit: ${daily_cost:.2f} > ${limit:.2f}",
                    "severity": "high",
                    "cost_amount": daily_cost
                }
                self.budget_alerts.append(alert)
                
        # Check overall budget
        total_daily_cost = self.get_daily_cost()
        if total_daily_cost > self.daily_budget:
            alert = {
                "timestamp": current_time,
                "type": "daily_budget_exceeded",
                "message": f"Daily budget exceeded: ${total_daily_cost:.2f} > ${self.daily_budget:.2f}",
                "severity": "critical",
                "cost_amount": total_daily_cost
            }
            self.budget_alerts.append(alert)
            
    def _persist_usage_record(self, record: UsageRecord) -> None:
        """Persist usage record to database."""
        if not self.db_connection:
            return
            
        try:
            labels_json = json.dumps(record.labels) if record.labels else None
            
            self.db_connection.execute("""
                INSERT INTO usage_records 
                (timestamp, agent_id, model_name, provider, input_tokens, output_tokens, 
                 total_tokens, cost, request_id, success, cached, labels)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.timestamp, record.agent_id, record.model_name, record.provider,
                record.input_tokens, record.output_tokens, record.total_tokens,
                record.cost, record.request_id, record.success, record.cached, labels_json
            ))
            
            # Commit periodically
            if time.time() - getattr(self, '_last_commit', 0) > 10:
                self.db_connection.commit()
                self._last_commit = time.time()
                
        except Exception as e:
            logger.error(f"Failed to persist usage record: {e}")


class CostOptimizer:
    """
    Provides cost optimization strategies and recommendations.
    """
    
    def __init__(self, cost_tracker: CostTracker):
        """
        Initialize cost optimizer.
        
        Args:
            cost_tracker: CostTracker instance
        """
        self.cost_tracker = cost_tracker
        
    def recommend_model_selection(
        self,
        task_complexity: str,
        latency_requirement: str,
        accuracy_requirement: str
    ) -> List[str]:
        """
        Recommend models based on requirements.
        
        Args:
            task_complexity: simple, medium, complex
            latency_requirement: low, medium, high
            accuracy_requirement: low, medium, high
            
        Returns:
            List of recommended model names
        """
        recommendations = []
        
        # Simple task recommendations
        if task_complexity == "simple":
            if latency_requirement == "low":
                recommendations.extend(["gpt-3.5-turbo", "claude-3-haiku"])
            else:
                recommendations.extend(["gpt-3.5-turbo", "claude-3-haiku", "gemini-pro"])
                
        # Medium complexity tasks
        elif task_complexity == "medium":
            if accuracy_requirement == "high":
                recommendations.extend(["claude-3-sonnet", "gpt-4-turbo"])
            else:
                recommendations.extend(["gpt-3.5-turbo", "claude-3-sonnet"])
                
        # Complex tasks
        elif task_complexity == "complex":
            if accuracy_requirement == "high":
                recommendations.extend(["gpt-4", "claude-3-opus"])
            else:
                recommendations.extend(["gpt-4-turbo", "claude-3-sonnet"])
                
        # Filter by available models
        available_models = set(self.cost_tracker.model_pricing.keys())
        recommendations = [m for m in recommendations if m in available_models]
        
        # Sort by cost efficiency
        model_comparison = self.cost_tracker.get_model_comparison()
        recommendations.sort(key=lambda m: model_comparison.get(m, {}).get("avg_cost_per_token", float('inf')))
        
        return recommendations[:3]  # Return top 3
        
    def estimate_monthly_cost(
        self,
        daily_requests: int,
        avg_input_tokens: int,
        avg_output_tokens: int,
        model_name: str
    ) -> Dict[str, float]:
        """
        Estimate monthly cost for given usage pattern.
        
        Args:
            daily_requests: Number of requests per day
            avg_input_tokens: Average input tokens per request
            avg_output_tokens: Average output tokens per request
            model_name: Model to use
            
        Returns:
            Cost breakdown and total
        """
        daily_cost = self.cost_tracker.calculate_cost(
            model_name=model_name,
            input_tokens=daily_requests * avg_input_tokens,
            output_tokens=daily_requests * avg_output_tokens
        )
        
        return {
            "daily_cost": daily_cost,
            "weekly_cost": daily_cost * 7,
            "monthly_cost": daily_cost * 30,
            "yearly_cost": daily_cost * 365,
            "cost_per_request": daily_cost / daily_requests,
            "model_name": model_name
        }
        
    def compare_model_costs(
        self,
        model_names: List[str],
        daily_requests: int,
        avg_input_tokens: int,
        avg_output_tokens: int
    ) -> Dict[str, Dict[str, float]]:
        """Compare costs across multiple models."""
        comparison = {}
        
        for model_name in model_names:
            if model_name in self.cost_tracker.model_pricing:
                comparison[model_name] = self.estimate_monthly_cost(
                    daily_requests=daily_requests,
                    avg_input_tokens=avg_input_tokens,
                    avg_output_tokens=avg_output_tokens,
                    model_name=model_name
                )
                
        return comparison