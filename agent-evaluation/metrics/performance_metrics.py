"""
Performance Metrics - Comprehensive performance monitoring for AI agents.

This module provides detailed performance tracking including latency, throughput,
resource usage, and service-level metrics with real-time monitoring capabilities.
"""

import asyncio
import time
import logging
import statistics
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import deque, defaultdict
import threading
import psutil
import sqlite3
import json

logger = logging.getLogger(__name__)


@dataclass
class PerformanceSnapshot:
    """Single performance measurement snapshot."""
    timestamp: float
    agent_id: str
    metric_name: str
    value: float
    unit: str
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class LatencyMetrics:
    """Latency-specific metrics."""
    p50: float = 0.0
    p75: float = 0.0
    p90: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    mean: float = 0.0
    min: float = float('inf')
    max: float = 0.0
    count: int = 0


@dataclass
class ThroughputMetrics:
    """Throughput-specific metrics."""
    requests_per_second: float = 0.0
    messages_per_second: float = 0.0
    tokens_per_second: float = 0.0
    total_requests: int = 0
    total_messages: int = 0
    total_tokens: int = 0


@dataclass
class ResourceMetrics:
    """Resource usage metrics."""
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    memory_percent: float = 0.0
    network_bytes_sent: int = 0
    network_bytes_recv: int = 0
    disk_io_read: int = 0
    disk_io_write: int = 0


@dataclass
class AgentMetrics:
    """Comprehensive agent performance metrics."""
    agent_id: str
    latency: LatencyMetrics = field(default_factory=LatencyMetrics)
    throughput: ThroughputMetrics = field(default_factory=ThroughputMetrics)
    resources: ResourceMetrics = field(default_factory=ResourceMetrics)
    error_rate: float = 0.0
    success_rate: float = 1.0
    availability: float = 1.0
    last_updated: float = field(default_factory=time.time)


class PerformanceCollector:
    """
    Collects and aggregates performance metrics for agents.
    
    Features:
    - Real-time metric collection
    - Statistical aggregation
    - Time-window analysis
    - Percentile calculations
    - Resource monitoring
    - Historical data storage
    """
    
    def __init__(
        self,
        window_size: int = 1000,
        collection_interval: float = 1.0,
        db_path: str = "metrics.db",
        enable_persistence: bool = True
    ):
        """
        Initialize performance collector.
        
        Args:
            window_size: Size of sliding window for metrics
            collection_interval: Collection interval in seconds
            db_path: SQLite database path for persistence
            enable_persistence: Enable metric persistence
        """
        self.window_size = window_size
        self.collection_interval = collection_interval
        self.db_path = db_path
        self.enable_persistence = enable_persistence
        
        # Metric storage
        self.latency_data: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window_size))
        self.throughput_counters: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.error_counters: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.agent_metrics: Dict[str, AgentMetrics] = {}
        
        # Timing tracking
        self.request_start_times: Dict[str, float] = {}
        self.last_collection_time = time.time()
        
        # Background collection
        self.running = False
        self.collection_task: Optional[asyncio.Task] = None
        
        # Database connection
        self.db_connection: Optional[sqlite3.Connection] = None
        
        if self.enable_persistence:
            self._init_database()
            
    def _init_database(self) -> None:
        """Initialize SQLite database for metric storage."""
        try:
            self.db_connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False
            )
            
            # Create tables
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS performance_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    agent_id TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    labels TEXT,
                    INDEX(timestamp),
                    INDEX(agent_id),
                    INDEX(metric_name)
                )
            """)
            
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS agent_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    agent_id TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    INDEX(timestamp),
                    INDEX(agent_id)
                )
            """)
            
            self.db_connection.commit()
            logger.info(f"Initialized metrics database: {self.db_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            self.enable_persistence = False
            
    async def start_collection(self) -> None:
        """Start background metric collection."""
        if self.running:
            return
            
        self.running = True
        self.collection_task = asyncio.create_task(self._collection_loop())
        logger.info("Started performance collection")
        
    async def stop_collection(self) -> None:
        """Stop background metric collection."""
        self.running = False
        
        if self.collection_task:
            self.collection_task.cancel()
            try:
                await self.collection_task
            except asyncio.CancelledError:
                pass
                
        if self.db_connection:
            self.db_connection.close()
            
        logger.info("Stopped performance collection")
        
    def record_request_start(self, agent_id: str, request_id: str) -> None:
        """Record the start of a request for latency tracking."""
        self.request_start_times[f"{agent_id}:{request_id}"] = time.time()
        
    def record_request_end(
        self,
        agent_id: str,
        request_id: str,
        success: bool = True,
        tokens_used: int = 0
    ) -> Optional[float]:
        """
        Record the end of a request and calculate latency.
        
        Args:
            agent_id: Agent identifier
            request_id: Request identifier
            success: Whether request was successful
            tokens_used: Number of tokens used
            
        Returns:
            Request latency in seconds
        """
        key = f"{agent_id}:{request_id}"
        
        if key not in self.request_start_times:
            logger.warning(f"No start time found for request {key}")
            return None
            
        start_time = self.request_start_times.pop(key)
        latency = time.time() - start_time
        
        # Record latency
        self.latency_data[agent_id].append(latency)
        
        # Update counters
        self.throughput_counters[agent_id]["total_requests"] += 1
        self.throughput_counters[agent_id]["total_tokens"] += tokens_used
        
        if success:
            self.throughput_counters[agent_id]["successful_requests"] += 1
        else:
            self.error_counters[agent_id]["failed_requests"] += 1
            
        # Persist to database
        if self.enable_persistence:
            self._persist_metric(
                agent_id=agent_id,
                metric_name="latency",
                value=latency,
                unit="seconds",
                labels={"success": str(success), "request_id": request_id}
            )
            
        return latency
        
    def record_message(self, agent_id: str, message_size: int = 1) -> None:
        """Record a message for throughput tracking."""
        self.throughput_counters[agent_id]["total_messages"] += message_size
        
    def record_error(
        self,
        agent_id: str,
        error_type: str = "general",
        severity: str = "error"
    ) -> None:
        """Record an error occurrence."""
        self.error_counters[agent_id][f"{error_type}_{severity}"] += 1
        self.error_counters[agent_id]["total_errors"] += 1
        
    def get_agent_metrics(self, agent_id: str) -> AgentMetrics:
        """Get current metrics for a specific agent."""
        if agent_id not in self.agent_metrics:
            self.agent_metrics[agent_id] = AgentMetrics(agent_id=agent_id)
            
        metrics = self.agent_metrics[agent_id]
        
        # Update latency metrics
        if agent_id in self.latency_data and self.latency_data[agent_id]:
            latencies = list(self.latency_data[agent_id])
            metrics.latency = self._calculate_latency_metrics(latencies)
            
        # Update throughput metrics
        metrics.throughput = self._calculate_throughput_metrics(agent_id)
        
        # Update error rates
        metrics.error_rate = self._calculate_error_rate(agent_id)
        metrics.success_rate = 1.0 - metrics.error_rate
        
        # Update resource metrics
        metrics.resources = self._get_resource_metrics()
        
        # Update availability (simplified)
        metrics.availability = self._calculate_availability(agent_id)
        
        metrics.last_updated = time.time()
        
        return metrics
        
    def get_all_metrics(self) -> Dict[str, AgentMetrics]:
        """Get metrics for all agents."""
        all_agent_ids = set(self.latency_data.keys()) | set(self.throughput_counters.keys())
        
        return {
            agent_id: self.get_agent_metrics(agent_id)
            for agent_id in all_agent_ids
        }
        
    def get_historical_metrics(
        self,
        agent_id: Optional[str] = None,
        metric_name: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        limit: int = 1000
    ) -> List[PerformanceSnapshot]:
        """
        Get historical metrics from database.
        
        Args:
            agent_id: Filter by agent ID
            metric_name: Filter by metric name
            start_time: Start timestamp
            end_time: End timestamp
            limit: Maximum number of records
            
        Returns:
            List of performance snapshots
        """
        if not self.enable_persistence or not self.db_connection:
            return []
            
        query = "SELECT timestamp, agent_id, metric_name, value, unit, labels FROM performance_metrics WHERE 1=1"
        params = []
        
        if agent_id:
            query += " AND agent_id = ?"
            params.append(agent_id)
            
        if metric_name:
            query += " AND metric_name = ?"
            params.append(metric_name)
            
        if start_time:
            query += " AND timestamp >= ?"
            params.append(start_time)
            
        if end_time:
            query += " AND timestamp <= ?"
            params.append(end_time)
            
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        try:
            cursor = self.db_connection.execute(query, params)
            snapshots = []
            
            for row in cursor.fetchall():
                timestamp, agent_id, metric_name, value, unit, labels_json = row
                labels = json.loads(labels_json) if labels_json else {}
                
                snapshots.append(PerformanceSnapshot(
                    timestamp=timestamp,
                    agent_id=agent_id,
                    metric_name=metric_name,
                    value=value,
                    unit=unit,
                    labels=labels
                ))
                
            return snapshots
            
        except Exception as e:
            logger.error(f"Failed to get historical metrics: {e}")
            return []
            
    def get_performance_summary(self, time_window: int = 3600) -> Dict[str, Any]:
        """
        Get performance summary for all agents.
        
        Args:
            time_window: Time window in seconds
            
        Returns:
            Performance summary
        """
        current_time = time.time()
        all_metrics = self.get_all_metrics()
        
        summary = {
            "timestamp": current_time,
            "time_window": time_window,
            "agent_count": len(all_metrics),
            "overall_metrics": {
                "avg_latency": 0.0,
                "total_throughput": 0.0,
                "avg_error_rate": 0.0,
                "avg_availability": 0.0
            },
            "agent_metrics": {},
            "top_performers": {
                "lowest_latency": [],
                "highest_throughput": [],
                "lowest_error_rate": []
            }
        }
        
        if not all_metrics:
            return summary
            
        # Calculate overall metrics
        latencies = [m.latency.mean for m in all_metrics.values() if m.latency.mean > 0]
        throughputs = [m.throughput.requests_per_second for m in all_metrics.values()]
        error_rates = [m.error_rate for m in all_metrics.values()]
        availabilities = [m.availability for m in all_metrics.values()]
        
        summary["overall_metrics"] = {
            "avg_latency": statistics.mean(latencies) if latencies else 0.0,
            "total_throughput": sum(throughputs),
            "avg_error_rate": statistics.mean(error_rates) if error_rates else 0.0,
            "avg_availability": statistics.mean(availabilities) if availabilities else 1.0
        }
        
        # Agent-specific metrics
        for agent_id, metrics in all_metrics.items():
            summary["agent_metrics"][agent_id] = {
                "latency_p95": metrics.latency.p95,
                "requests_per_second": metrics.throughput.requests_per_second,
                "error_rate": metrics.error_rate,
                "availability": metrics.availability,
                "cpu_percent": metrics.resources.cpu_percent,
                "memory_mb": metrics.resources.memory_mb
            }
            
        # Top performers
        sorted_by_latency = sorted(
            all_metrics.items(),
            key=lambda x: x[1].latency.mean
        )
        summary["top_performers"]["lowest_latency"] = [
            {"agent_id": agent_id, "latency": metrics.latency.mean}
            for agent_id, metrics in sorted_by_latency[:5]
            if metrics.latency.mean > 0
        ]
        
        sorted_by_throughput = sorted(
            all_metrics.items(),
            key=lambda x: x[1].throughput.requests_per_second,
            reverse=True
        )
        summary["top_performers"]["highest_throughput"] = [
            {"agent_id": agent_id, "throughput": metrics.throughput.requests_per_second}
            for agent_id, metrics in sorted_by_throughput[:5]
        ]
        
        sorted_by_error_rate = sorted(
            all_metrics.items(),
            key=lambda x: x[1].error_rate
        )
        summary["top_performers"]["lowest_error_rate"] = [
            {"agent_id": agent_id, "error_rate": metrics.error_rate}
            for agent_id, metrics in sorted_by_error_rate[:5]
        ]
        
        return summary
        
    def _calculate_latency_metrics(self, latencies: List[float]) -> LatencyMetrics:
        """Calculate latency percentiles and statistics."""
        if not latencies:
            return LatencyMetrics()
            
        sorted_latencies = sorted(latencies)
        count = len(sorted_latencies)
        
        return LatencyMetrics(
            p50=self._percentile(sorted_latencies, 50),
            p75=self._percentile(sorted_latencies, 75),
            p90=self._percentile(sorted_latencies, 90),
            p95=self._percentile(sorted_latencies, 95),
            p99=self._percentile(sorted_latencies, 99),
            mean=statistics.mean(latencies),
            min=min(latencies),
            max=max(latencies),
            count=count
        )
        
    def _calculate_throughput_metrics(self, agent_id: str) -> ThroughputMetrics:
        """Calculate throughput metrics for an agent."""
        counters = self.throughput_counters[agent_id]
        current_time = time.time()
        time_window = min(60, current_time - self.last_collection_time)  # 1 minute window
        
        if time_window <= 0:
            time_window = 1
            
        return ThroughputMetrics(
            requests_per_second=counters.get("total_requests", 0) / time_window,
            messages_per_second=counters.get("total_messages", 0) / time_window,
            tokens_per_second=counters.get("total_tokens", 0) / time_window,
            total_requests=counters.get("total_requests", 0),
            total_messages=counters.get("total_messages", 0),
            total_tokens=counters.get("total_tokens", 0)
        )
        
    def _calculate_error_rate(self, agent_id: str) -> float:
        """Calculate error rate for an agent."""
        error_counts = self.error_counters[agent_id]
        total_errors = error_counts.get("total_errors", 0)
        
        throughput = self.throughput_counters[agent_id]
        total_requests = throughput.get("total_requests", 0)
        
        if total_requests == 0:
            return 0.0
            
        return total_errors / total_requests
        
    def _calculate_availability(self, agent_id: str) -> float:
        """Calculate availability for an agent (simplified)."""
        # In a real implementation, this would track uptime/downtime
        error_rate = self._calculate_error_rate(agent_id)
        return max(0.0, 1.0 - (error_rate * 2))  # Simplified calculation
        
    def _get_resource_metrics(self) -> ResourceMetrics:
        """Get current system resource metrics."""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=None)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_mb = memory.used / (1024 * 1024)
            memory_percent = memory.percent
            
            # Network I/O
            network = psutil.net_io_counters()
            network_sent = network.bytes_sent
            network_recv = network.bytes_recv
            
            # Disk I/O
            disk = psutil.disk_io_counters()
            disk_read = disk.read_bytes if disk else 0
            disk_write = disk.write_bytes if disk else 0
            
            return ResourceMetrics(
                cpu_percent=cpu_percent,
                memory_mb=memory_mb,
                memory_percent=memory_percent,
                network_bytes_sent=network_sent,
                network_bytes_recv=network_recv,
                disk_io_read=disk_read,
                disk_io_write=disk_write
            )
            
        except Exception as e:
            logger.error(f"Failed to get resource metrics: {e}")
            return ResourceMetrics()
            
    def _persist_metric(
        self,
        agent_id: str,
        metric_name: str,
        value: float,
        unit: str,
        labels: Optional[Dict[str, str]] = None
    ) -> None:
        """Persist a metric to database."""
        if not self.db_connection:
            return
            
        try:
            labels_json = json.dumps(labels) if labels else None
            
            self.db_connection.execute(
                "INSERT INTO performance_metrics (timestamp, agent_id, metric_name, value, unit, labels) VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), agent_id, metric_name, value, unit, labels_json)
            )
            
            # Commit periodically to avoid too frequent writes
            if time.time() - getattr(self, '_last_commit', 0) > 10:
                self.db_connection.commit()
                self._last_commit = time.time()
                
        except Exception as e:
            logger.error(f"Failed to persist metric: {e}")
            
    async def _collection_loop(self) -> None:
        """Background loop for metric collection and aggregation."""
        logger.info("Started metrics collection loop")
        
        while self.running:
            try:
                current_time = time.time()
                
                # Reset counters for next collection window
                time_delta = current_time - self.last_collection_time
                self.last_collection_time = current_time
                
                # Persist agent summaries
                if self.enable_persistence:
                    await self._persist_agent_summaries()
                    
                # Clean up old data
                await self._cleanup_old_data()
                
                await asyncio.sleep(self.collection_interval)
                
            except Exception as e:
                logger.error(f"Error in collection loop: {e}")
                await asyncio.sleep(self.collection_interval)
                
        logger.info("Stopped metrics collection loop")
        
    async def _persist_agent_summaries(self) -> None:
        """Persist agent metric summaries to database."""
        if not self.db_connection:
            return
            
        all_metrics = self.get_all_metrics()
        
        for agent_id, metrics in all_metrics.items():
            try:
                metrics_dict = {
                    "agent_id": agent_id,
                    "latency": {
                        "p50": metrics.latency.p50,
                        "p95": metrics.latency.p95,
                        "p99": metrics.latency.p99,
                        "mean": metrics.latency.mean
                    },
                    "throughput": {
                        "requests_per_second": metrics.throughput.requests_per_second,
                        "total_requests": metrics.throughput.total_requests
                    },
                    "error_rate": metrics.error_rate,
                    "availability": metrics.availability,
                    "resources": {
                        "cpu_percent": metrics.resources.cpu_percent,
                        "memory_mb": metrics.resources.memory_mb
                    }
                }
                
                self.db_connection.execute(
                    "INSERT INTO agent_summaries (timestamp, agent_id, metrics_json) VALUES (?, ?, ?)",
                    (time.time(), agent_id, json.dumps(metrics_dict))
                )
                
            except Exception as e:
                logger.error(f"Failed to persist summary for {agent_id}: {e}")
                
        try:
            self.db_connection.commit()
        except Exception as e:
            logger.error(f"Failed to commit summaries: {e}")
            
    async def _cleanup_old_data(self) -> None:
        """Clean up old metric data."""
        # Clean up in-memory data
        cutoff_time = time.time() - 3600  # Keep 1 hour of data
        
        # Clean up old request start times
        expired_keys = [
            key for key, start_time in self.request_start_times.items()
            if start_time < cutoff_time
        ]
        
        for key in expired_keys:
            del self.request_start_times[key]
            
        # Clean up database (keep 7 days)
        if self.enable_persistence and self.db_connection:
            try:
                old_cutoff = time.time() - (7 * 24 * 3600)
                self.db_connection.execute(
                    "DELETE FROM performance_metrics WHERE timestamp < ?",
                    (old_cutoff,)
                )
                self.db_connection.execute(
                    "DELETE FROM agent_summaries WHERE timestamp < ?",
                    (old_cutoff,)
                )
                self.db_connection.commit()
                
            except Exception as e:
                logger.error(f"Failed to cleanup old data: {e}")
                
    @staticmethod
    def _percentile(data: List[float], percentile: float) -> float:
        """Calculate percentile of a sorted list."""
        if not data:
            return 0.0
            
        index = (percentile / 100) * (len(data) - 1)
        
        if index.is_integer():
            return data[int(index)]
        else:
            lower = data[int(index)]
            upper = data[int(index) + 1]
            return lower + (upper - lower) * (index - int(index))


class PerformanceMonitor:
    """
    Context manager for monitoring agent performance.
    
    Usage:
        async with PerformanceMonitor(collector, "agent_id", "request_id"):
            # Perform agent operation
            result = await agent.process()
    """
    
    def __init__(
        self,
        collector: PerformanceCollector,
        agent_id: str,
        request_id: str,
        expected_tokens: int = 0
    ):
        """
        Initialize performance monitor.
        
        Args:
            collector: Performance collector instance
            agent_id: Agent identifier
            request_id: Request identifier
            expected_tokens: Expected token usage
        """
        self.collector = collector
        self.agent_id = agent_id
        self.request_id = request_id
        self.expected_tokens = expected_tokens
        self.success = True
        
    async def __aenter__(self):
        """Start monitoring."""
        self.collector.record_request_start(self.agent_id, self.request_id)
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """End monitoring and record results."""
        self.success = exc_type is None
        
        if not self.success:
            self.collector.record_error(
                self.agent_id,
                error_type=exc_type.__name__ if exc_type else "unknown",
                severity="error"
            )
            
        latency = self.collector.record_request_end(
            self.agent_id,
            self.request_id,
            success=self.success,
            tokens_used=self.expected_tokens
        )
        
        if latency is not None:
            logger.debug(f"Request {self.request_id} completed in {latency:.3f}s")
            
    def set_token_usage(self, tokens: int) -> None:
        """Update actual token usage."""
        self.expected_tokens = tokens