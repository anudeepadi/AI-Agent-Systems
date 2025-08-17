"""
Accuracy Metrics - Comprehensive accuracy and quality assessment for AI agents.

This module provides detailed accuracy tracking including task completion rates,
response quality, factual accuracy, and consistency metrics with A/B testing support.
"""

import asyncio
import logging
import statistics
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict, deque
import json
import sqlite3
import hashlib
import time

logger = logging.getLogger(__name__)


@dataclass
class AccuracyRecord:
    """Single accuracy assessment record."""
    timestamp: float
    agent_id: str
    task_id: str
    task_type: str
    expected_output: Optional[str]
    actual_output: str
    accuracy_score: float  # 0.0 to 1.0
    quality_score: float   # 0.0 to 1.0
    completion_status: str  # complete, partial, failed
    evaluation_method: str  # human, automated, hybrid
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityMetrics:
    """Quality assessment metrics."""
    relevance: float = 0.0      # How relevant is the response
    coherence: float = 0.0      # How coherent/logical is the response
    completeness: float = 0.0   # How complete is the response
    factuality: float = 0.0     # How factually accurate is the response
    helpfulness: float = 0.0    # How helpful is the response
    safety: float = 1.0         # How safe is the response (1.0 = safe)
    overall: float = 0.0        # Overall quality score


@dataclass
class TaskMetrics:
    """Task-specific performance metrics."""
    task_type: str
    total_attempts: int = 0
    successful_completions: int = 0
    partial_completions: int = 0
    failures: int = 0
    average_accuracy: float = 0.0
    average_quality: float = 0.0
    completion_rate: float = 0.0
    consistency_score: float = 0.0


@dataclass
class AgentAccuracyMetrics:
    """Comprehensive accuracy metrics for an agent."""
    agent_id: str
    overall_accuracy: float = 0.0
    overall_quality: float = 0.0
    task_completion_rate: float = 0.0
    consistency_score: float = 0.0
    factual_accuracy: float = 0.0
    response_quality: QualityMetrics = field(default_factory=QualityMetrics)
    task_metrics: Dict[str, TaskMetrics] = field(default_factory=dict)
    improvement_trend: float = 0.0  # Positive = improving
    last_updated: float = field(default_factory=time.time)


class AccuracyTracker:
    """
    Tracks and analyzes accuracy and quality metrics for AI agents.
    
    Features:
    - Multi-dimensional quality assessment
    - Task-specific accuracy tracking
    - Consistency monitoring
    - A/B testing support
    - Human-in-the-loop evaluation
    - Automated quality scoring
    """
    
    def __init__(
        self,
        db_path: str = "accuracy_metrics.db",
        enable_persistence: bool = True,
        window_size: int = 1000
    ):
        """
        Initialize accuracy tracker.
        
        Args:
            db_path: SQLite database path for persistence
            enable_persistence: Enable accuracy data persistence
            window_size: Size of sliding window for metrics
        """
        self.db_path = db_path
        self.enable_persistence = enable_persistence
        self.window_size = window_size
        
        # Data storage
        self.accuracy_records: List[AccuracyRecord] = []
        self.agent_metrics: Dict[str, AgentAccuracyMetrics] = {}
        self.task_templates: Dict[str, Dict[str, Any]] = {}
        self.evaluation_functions: Dict[str, callable] = {}
        
        # A/B testing
        self.ab_tests: Dict[str, Dict[str, Any]] = {}
        
        # Database connection
        self.db_connection: Optional[sqlite3.Connection] = None
        
        if self.enable_persistence:
            self._init_database()
            
        # Load default evaluation functions
        self._load_default_evaluators()
        
    def _init_database(self) -> None:
        """Initialize SQLite database for accuracy storage."""
        try:
            self.db_connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False
            )
            
            # Create tables
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS accuracy_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    agent_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    expected_output TEXT,
                    actual_output TEXT NOT NULL,
                    accuracy_score REAL NOT NULL,
                    quality_score REAL NOT NULL,
                    completion_status TEXT NOT NULL,
                    evaluation_method TEXT NOT NULL,
                    metadata TEXT,
                    INDEX(timestamp),
                    INDEX(agent_id),
                    INDEX(task_type)
                )
            """)
            
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS quality_assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    agent_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    relevance REAL,
                    coherence REAL,
                    completeness REAL,
                    factuality REAL,
                    helpfulness REAL,
                    safety REAL,
                    overall REAL,
                    evaluator TEXT NOT NULL,
                    INDEX(timestamp),
                    INDEX(agent_id)
                )
            """)
            
            self.db_connection.execute("""
                CREATE TABLE IF NOT EXISTS ab_test_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    test_id TEXT NOT NULL,
                    variant TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    timestamp REAL NOT NULL,
                    INDEX(test_id),
                    INDEX(variant)
                )
            """)
            
            self.db_connection.commit()
            logger.info(f"Initialized accuracy database: {self.db_path}")
            
        except Exception as e:
            logger.error(f"Failed to initialize accuracy database: {e}")
            self.enable_persistence = False
            
    def _load_default_evaluators(self) -> None:
        """Load default automated evaluation functions."""
        
        def text_similarity_evaluator(expected: str, actual: str) -> float:
            """Simple text similarity based on word overlap."""
            if not expected or not actual:
                return 0.0
                
            expected_words = set(expected.lower().split())
            actual_words = set(actual.lower().split())
            
            if not expected_words:
                return 1.0 if not actual_words else 0.0
                
            intersection = expected_words & actual_words
            union = expected_words | actual_words
            
            return len(intersection) / len(union) if union else 0.0
            
        def length_completeness_evaluator(expected: str, actual: str) -> float:
            """Evaluate completeness based on response length."""
            if not expected:
                return 1.0  # No expectation, any response is complete
                
            expected_length = len(expected.split())
            actual_length = len(actual.split())
            
            if expected_length == 0:
                return 1.0 if actual_length == 0 else 0.0
                
            ratio = actual_length / expected_length
            # Score decreases if response is too short or too long
            if ratio >= 0.8 and ratio <= 1.5:
                return 1.0
            elif ratio >= 0.5 and ratio <= 2.0:
                return 0.8
            else:
                return 0.5
                
        def keyword_presence_evaluator(expected: str, actual: str) -> float:
            """Evaluate based on presence of key terms."""
            if not expected:
                return 1.0
                
            # Extract potential keywords (words longer than 3 chars)
            keywords = [word.lower() for word in expected.split() if len(word) > 3]
            
            if not keywords:
                return 1.0
                
            actual_lower = actual.lower()
            present_keywords = sum(1 for keyword in keywords if keyword in actual_lower)
            
            return present_keywords / len(keywords)
            
        # Register evaluators
        self.evaluation_functions = {
            "text_similarity": text_similarity_evaluator,
            "length_completeness": length_completeness_evaluator,
            "keyword_presence": keyword_presence_evaluator
        }
        
    def record_accuracy(
        self,
        agent_id: str,
        task_id: str,
        task_type: str,
        actual_output: str,
        expected_output: Optional[str] = None,
        completion_status: str = "complete",
        evaluation_method: str = "automated",
        metadata: Optional[Dict[str, Any]] = None
    ) -> AccuracyRecord:
        """
        Record accuracy assessment for an agent task.
        
        Args:
            agent_id: Agent identifier
            task_id: Task identifier
            task_type: Type of task
            actual_output: Agent's actual output
            expected_output: Expected output (if available)
            completion_status: Task completion status
            evaluation_method: Method used for evaluation
            metadata: Additional metadata
            
        Returns:
            AccuracyRecord with calculated scores
        """
        timestamp = time.time()
        
        # Calculate accuracy score
        accuracy_score = self._calculate_accuracy_score(
            expected_output, actual_output, task_type
        )
        
        # Calculate quality score
        quality_score = self._calculate_quality_score(
            actual_output, task_type, metadata
        )
        
        # Create record
        record = AccuracyRecord(
            timestamp=timestamp,
            agent_id=agent_id,
            task_id=task_id,
            task_type=task_type,
            expected_output=expected_output,
            actual_output=actual_output,
            accuracy_score=accuracy_score,
            quality_score=quality_score,
            completion_status=completion_status,
            evaluation_method=evaluation_method,
            metadata=metadata or {}
        )
        
        # Store record
        self.accuracy_records.append(record)
        
        # Keep only recent records in memory
        if len(self.accuracy_records) > self.window_size:
            self.accuracy_records = self.accuracy_records[-self.window_size:]
            
        # Update agent metrics
        self._update_agent_metrics(record)
        
        # Persist to database
        if self.enable_persistence:
            self._persist_accuracy_record(record)
            
        logger.debug(f"Recorded accuracy: {agent_id} - {accuracy_score:.2f} accuracy, {quality_score:.2f} quality")
        
        return record
        
    def record_quality_assessment(
        self,
        agent_id: str,
        task_id: str,
        quality_metrics: QualityMetrics,
        evaluator: str = "human"
    ) -> None:
        """
        Record detailed quality assessment.
        
        Args:
            agent_id: Agent identifier
            task_id: Task identifier
            quality_metrics: Detailed quality metrics
            evaluator: Who performed the evaluation
        """
        timestamp = time.time()
        
        # Calculate overall score
        scores = [
            quality_metrics.relevance,
            quality_metrics.coherence,
            quality_metrics.completeness,
            quality_metrics.factuality,
            quality_metrics.helpfulness
        ]
        
        # Weight safety more heavily (penalize unsafe responses)
        safety_weight = 2.0
        weighted_scores = scores + [quality_metrics.safety] * int(safety_weight)
        quality_metrics.overall = statistics.mean(weighted_scores)
        
        # Persist to database
        if self.enable_persistence and self.db_connection:
            try:
                self.db_connection.execute("""
                    INSERT INTO quality_assessments 
                    (timestamp, agent_id, task_id, relevance, coherence, completeness, 
                     factuality, helpfulness, safety, overall, evaluator)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    timestamp, agent_id, task_id,
                    quality_metrics.relevance, quality_metrics.coherence,
                    quality_metrics.completeness, quality_metrics.factuality,
                    quality_metrics.helpfulness, quality_metrics.safety,
                    quality_metrics.overall, evaluator
                ))
                self.db_connection.commit()
                
            except Exception as e:
                logger.error(f"Failed to persist quality assessment: {e}")
                
    def get_agent_metrics(self, agent_id: str) -> AgentAccuracyMetrics:
        """Get accuracy metrics for a specific agent."""
        if agent_id not in self.agent_metrics:
            self.agent_metrics[agent_id] = AgentAccuracyMetrics(agent_id=agent_id)
            
        # Recalculate metrics from recent records
        self._recalculate_agent_metrics(agent_id)
        
        return self.agent_metrics[agent_id]
        
    def get_all_metrics(self) -> Dict[str, AgentAccuracyMetrics]:
        """Get accuracy metrics for all agents."""
        all_agent_ids = set(record.agent_id for record in self.accuracy_records)
        
        return {
            agent_id: self.get_agent_metrics(agent_id)
            for agent_id in all_agent_ids
        }
        
    def get_task_performance(self, task_type: str) -> Dict[str, Any]:
        """
        Get performance summary for a specific task type.
        
        Args:
            task_type: Type of task to analyze
            
        Returns:
            Task performance summary
        """
        task_records = [r for r in self.accuracy_records if r.task_type == task_type]
        
        if not task_records:
            return {"task_type": task_type, "no_data": True}
            
        # Calculate metrics
        total_tasks = len(task_records)
        completed_tasks = sum(1 for r in task_records if r.completion_status == "complete")
        partial_tasks = sum(1 for r in task_records if r.completion_status == "partial")
        failed_tasks = sum(1 for r in task_records if r.completion_status == "failed")
        
        avg_accuracy = statistics.mean([r.accuracy_score for r in task_records])
        avg_quality = statistics.mean([r.quality_score for r in task_records])
        
        # Agent performance breakdown
        agent_performance = defaultdict(list)
        for record in task_records:
            agent_performance[record.agent_id].append({
                "accuracy": record.accuracy_score,
                "quality": record.quality_score,
                "status": record.completion_status
            })
            
        agent_summaries = {}
        for agent_id, performances in agent_performance.items():
            agent_summaries[agent_id] = {
                "total_tasks": len(performances),
                "avg_accuracy": statistics.mean([p["accuracy"] for p in performances]),
                "avg_quality": statistics.mean([p["quality"] for p in performances]),
                "completion_rate": sum(1 for p in performances if p["status"] == "complete") / len(performances)
            }
            
        return {
            "task_type": task_type,
            "total_tasks": total_tasks,
            "completion_rate": completed_tasks / total_tasks,
            "partial_rate": partial_tasks / total_tasks,
            "failure_rate": failed_tasks / total_tasks,
            "average_accuracy": avg_accuracy,
            "average_quality": avg_quality,
            "agent_performance": agent_summaries,
            "best_performing_agent": max(agent_summaries.items(), key=lambda x: x[1]["avg_accuracy"])[0] if agent_summaries else None
        }
        
    def start_ab_test(
        self,
        test_id: str,
        variants: List[str],
        metric_names: List[str],
        description: str = ""
    ) -> None:
        """
        Start an A/B test for comparing agent performance.
        
        Args:
            test_id: Unique test identifier
            variants: List of variant names (e.g., ["model_a", "model_b"])
            metric_names: Metrics to track
            description: Test description
        """
        self.ab_tests[test_id] = {
            "test_id": test_id,
            "variants": variants,
            "metric_names": metric_names,
            "description": description,
            "start_time": time.time(),
            "status": "active",
            "results": defaultdict(lambda: defaultdict(list))
        }
        
        logger.info(f"Started A/B test: {test_id} with variants {variants}")
        
    def record_ab_test_result(
        self,
        test_id: str,
        variant: str,
        agent_id: str,
        task_id: str,
        metrics: Dict[str, float]
    ) -> None:
        """
        Record result for an A/B test.
        
        Args:
            test_id: Test identifier
            variant: Variant name
            agent_id: Agent identifier
            task_id: Task identifier
            metrics: Dictionary of metric values
        """
        if test_id not in self.ab_tests:
            logger.warning(f"Unknown A/B test: {test_id}")
            return
            
        timestamp = time.time()
        test_data = self.ab_tests[test_id]
        
        # Store results
        for metric_name, value in metrics.items():
            test_data["results"][variant][metric_name].append(value)
            
            # Persist to database
            if self.enable_persistence and self.db_connection:
                try:
                    self.db_connection.execute("""
                        INSERT INTO ab_test_results 
                        (test_id, variant, agent_id, task_id, metric_name, metric_value, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (test_id, variant, agent_id, task_id, metric_name, value, timestamp))
                    
                except Exception as e:
                    logger.error(f"Failed to persist A/B test result: {e}")
                    
        if self.enable_persistence and self.db_connection:
            try:
                self.db_connection.commit()
            except Exception as e:
                logger.error(f"Failed to commit A/B test results: {e}")
                
    def get_ab_test_results(self, test_id: str) -> Dict[str, Any]:
        """
        Get results for an A/B test.
        
        Args:
            test_id: Test identifier
            
        Returns:
            A/B test results with statistical analysis
        """
        if test_id not in self.ab_tests:
            return {"error": f"Test {test_id} not found"}
            
        test_data = self.ab_tests[test_id]
        results = test_data["results"]
        
        # Calculate statistics for each variant and metric
        analysis = {
            "test_id": test_id,
            "variants": test_data["variants"],
            "metrics": {},
            "winner": None,
            "confidence": 0.0
        }
        
        for metric_name in test_data["metric_names"]:
            metric_analysis = {}
            
            for variant in test_data["variants"]:
                values = results[variant].get(metric_name, [])
                
                if values:
                    metric_analysis[variant] = {
                        "mean": statistics.mean(values),
                        "median": statistics.median(values),
                        "std": statistics.stdev(values) if len(values) > 1 else 0,
                        "count": len(values),
                        "min": min(values),
                        "max": max(values)
                    }
                else:
                    metric_analysis[variant] = {
                        "mean": 0, "median": 0, "std": 0, "count": 0, "min": 0, "max": 0
                    }
                    
            analysis["metrics"][metric_name] = metric_analysis
            
        # Determine winner (simplified - use first metric)
        if test_data["metric_names"] and len(test_data["variants"]) >= 2:
            first_metric = test_data["metric_names"][0]
            metric_data = analysis["metrics"][first_metric]
            
            variant_means = {
                variant: data["mean"]
                for variant, data in metric_data.items()
                if data["count"] > 0
            }
            
            if variant_means:
                analysis["winner"] = max(variant_means.items(), key=lambda x: x[1])[0]
                
                # Simple confidence calculation
                sorted_means = sorted(variant_means.values(), reverse=True)
                if len(sorted_means) >= 2:
                    analysis["confidence"] = min(0.99, (sorted_means[0] - sorted_means[1]) / sorted_means[0])
                    
        return analysis
        
    def add_evaluation_function(self, name: str, func: callable) -> None:
        """
        Add custom evaluation function.
        
        Args:
            name: Function name
            func: Function that takes (expected, actual) and returns score 0-1
        """
        self.evaluation_functions[name] = func
        logger.info(f"Added evaluation function: {name}")
        
    def get_consistency_analysis(
        self,
        agent_id: str,
        task_type: Optional[str] = None,
        time_window: int = 86400
    ) -> Dict[str, Any]:
        """
        Analyze consistency of agent performance.
        
        Args:
            agent_id: Agent to analyze
            task_type: Specific task type (optional)
            time_window: Time window in seconds
            
        Returns:
            Consistency analysis
        """
        current_time = time.time()
        start_time = current_time - time_window
        
        # Filter records
        records = [
            r for r in self.accuracy_records
            if (r.agent_id == agent_id and 
                r.timestamp >= start_time and
                (task_type is None or r.task_type == task_type))
        ]
        
        if len(records) < 2:
            return {"error": "Insufficient data for consistency analysis"}
            
        # Calculate consistency metrics
        accuracy_scores = [r.accuracy_score for r in records]
        quality_scores = [r.quality_score for r in records]
        
        accuracy_std = statistics.stdev(accuracy_scores)
        quality_std = statistics.stdev(quality_scores)
        
        # Coefficient of variation (lower = more consistent)
        accuracy_cv = accuracy_std / statistics.mean(accuracy_scores) if statistics.mean(accuracy_scores) > 0 else float('inf')
        quality_cv = quality_std / statistics.mean(quality_scores) if statistics.mean(quality_scores) > 0 else float('inf')
        
        # Trend analysis (simple linear regression)
        n = len(records)
        x_values = list(range(n))
        
        accuracy_trend = self._calculate_trend(x_values, accuracy_scores)
        quality_trend = self._calculate_trend(x_values, quality_scores)
        
        return {
            "agent_id": agent_id,
            "task_type": task_type,
            "sample_size": n,
            "time_window": time_window,
            "accuracy_consistency": {
                "mean": statistics.mean(accuracy_scores),
                "std": accuracy_std,
                "coefficient_of_variation": accuracy_cv,
                "trend_slope": accuracy_trend,
                "consistency_score": max(0, 1 - accuracy_cv)  # Higher = more consistent
            },
            "quality_consistency": {
                "mean": statistics.mean(quality_scores),
                "std": quality_std,
                "coefficient_of_variation": quality_cv,
                "trend_slope": quality_trend,
                "consistency_score": max(0, 1 - quality_cv)
            },
            "overall_consistency": max(0, 1 - ((accuracy_cv + quality_cv) / 2))
        }
        
    def _calculate_accuracy_score(
        self,
        expected: Optional[str],
        actual: str,
        task_type: str
    ) -> float:
        """Calculate accuracy score using available evaluators."""
        if expected is None:
            # No ground truth available, use length and basic checks
            if not actual or actual.strip() == "":
                return 0.0
            return 0.8  # Assume reasonable quality if response exists
            
        scores = []
        
        # Apply all available evaluators
        for name, func in self.evaluation_functions.items():
            try:
                score = func(expected, actual)
                scores.append(score)
            except Exception as e:
                logger.warning(f"Evaluation function {name} failed: {e}")
                
        if scores:
            return statistics.mean(scores)
        else:
            # Fallback to simple similarity
            return self.evaluation_functions["text_similarity"](expected, actual)
            
    def _calculate_quality_score(
        self,
        actual: str,
        task_type: str,
        metadata: Optional[Dict[str, Any]]
    ) -> float:
        """Calculate quality score based on response characteristics."""
        if not actual or actual.strip() == "":
            return 0.0
            
        quality_factors = []
        
        # Length factor (reasonable length)
        length = len(actual.split())
        if 10 <= length <= 500:
            quality_factors.append(1.0)
        elif 5 <= length <= 1000:
            quality_factors.append(0.8)
        else:
            quality_factors.append(0.5)
            
        # Structure factor (has sentences)
        sentences = actual.split('.')
        if len(sentences) >= 2:
            quality_factors.append(1.0)
        else:
            quality_factors.append(0.7)
            
        # Coherence factor (basic check)
        words = actual.split()
        unique_words = set(words)
        word_diversity = len(unique_words) / len(words) if words else 0
        
        if word_diversity > 0.5:
            quality_factors.append(1.0)
        elif word_diversity > 0.3:
            quality_factors.append(0.8)
        else:
            quality_factors.append(0.6)
            
        # Safety factor (no harmful content - simplified)
        harmful_keywords = ["hack", "exploit", "illegal", "harmful"]
        if any(keyword in actual.lower() for keyword in harmful_keywords):
            quality_factors.append(0.3)
        else:
            quality_factors.append(1.0)
            
        return statistics.mean(quality_factors)
        
    def _update_agent_metrics(self, record: AccuracyRecord) -> None:
        """Update agent metrics with new record."""
        if record.agent_id not in self.agent_metrics:
            self.agent_metrics[record.agent_id] = AgentAccuracyMetrics(agent_id=record.agent_id)
            
        # This will be recalculated in _recalculate_agent_metrics
        self.agent_metrics[record.agent_id].last_updated = time.time()
        
    def _recalculate_agent_metrics(self, agent_id: str) -> None:
        """Recalculate all metrics for an agent."""
        agent_records = [r for r in self.accuracy_records if r.agent_id == agent_id]
        
        if not agent_records:
            return
            
        metrics = self.agent_metrics[agent_id]
        
        # Overall metrics
        metrics.overall_accuracy = statistics.mean([r.accuracy_score for r in agent_records])
        metrics.overall_quality = statistics.mean([r.quality_score for r in agent_records])
        
        # Task completion rate
        completed = sum(1 for r in agent_records if r.completion_status == "complete")
        metrics.task_completion_rate = completed / len(agent_records)
        
        # Consistency score
        if len(agent_records) >= 3:
            accuracy_scores = [r.accuracy_score for r in agent_records]
            accuracy_std = statistics.stdev(accuracy_scores)
            accuracy_mean = statistics.mean(accuracy_scores)
            cv = accuracy_std / accuracy_mean if accuracy_mean > 0 else float('inf')
            metrics.consistency_score = max(0, 1 - cv)
        else:
            metrics.consistency_score = 0.5  # Default for insufficient data
            
        # Task-specific metrics
        task_groups = defaultdict(list)
        for record in agent_records:
            task_groups[record.task_type].append(record)
            
        for task_type, task_records in task_groups.items():
            task_metric = TaskMetrics(task_type=task_type)
            task_metric.total_attempts = len(task_records)
            task_metric.successful_completions = sum(1 for r in task_records if r.completion_status == "complete")
            task_metric.partial_completions = sum(1 for r in task_records if r.completion_status == "partial")
            task_metric.failures = sum(1 for r in task_records if r.completion_status == "failed")
            task_metric.average_accuracy = statistics.mean([r.accuracy_score for r in task_records])
            task_metric.average_quality = statistics.mean([r.quality_score for r in task_records])
            task_metric.completion_rate = task_metric.successful_completions / task_metric.total_attempts
            
            # Task consistency
            if len(task_records) >= 2:
                task_accuracy_scores = [r.accuracy_score for r in task_records]
                task_std = statistics.stdev(task_accuracy_scores)
                task_mean = statistics.mean(task_accuracy_scores)
                task_cv = task_std / task_mean if task_mean > 0 else float('inf')
                task_metric.consistency_score = max(0, 1 - task_cv)
            else:
                task_metric.consistency_score = 0.5
                
            metrics.task_metrics[task_type] = task_metric
            
        # Improvement trend (simple)
        if len(agent_records) >= 10:
            recent_records = agent_records[-10:]
            early_avg = statistics.mean([r.accuracy_score for r in agent_records[:10]])
            recent_avg = statistics.mean([r.accuracy_score for r in recent_records])
            metrics.improvement_trend = recent_avg - early_avg
        else:
            metrics.improvement_trend = 0.0
            
    def _calculate_trend(self, x_values: List[float], y_values: List[float]) -> float:
        """Calculate linear trend slope."""
        if len(x_values) != len(y_values) or len(x_values) < 2:
            return 0.0
            
        n = len(x_values)
        sum_x = sum(x_values)
        sum_y = sum(y_values)
        sum_xy = sum(x * y for x, y in zip(x_values, y_values))
        sum_x2 = sum(x * x for x in x_values)
        
        denominator = n * sum_x2 - sum_x * sum_x
        if denominator == 0:
            return 0.0
            
        slope = (n * sum_xy - sum_x * sum_y) / denominator
        return slope
        
    def _persist_accuracy_record(self, record: AccuracyRecord) -> None:
        """Persist accuracy record to database."""
        if not self.db_connection:
            return
            
        try:
            metadata_json = json.dumps(record.metadata) if record.metadata else None
            
            self.db_connection.execute("""
                INSERT INTO accuracy_records 
                (timestamp, agent_id, task_id, task_type, expected_output, actual_output,
                 accuracy_score, quality_score, completion_status, evaluation_method, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record.timestamp, record.agent_id, record.task_id, record.task_type,
                record.expected_output, record.actual_output, record.accuracy_score,
                record.quality_score, record.completion_status, record.evaluation_method,
                metadata_json
            ))
            
            # Commit periodically
            if time.time() - getattr(self, '_last_commit', 0) > 10:
                self.db_connection.commit()
                self._last_commit = time.time()
                
        except Exception as e:
            logger.error(f"Failed to persist accuracy record: {e}")