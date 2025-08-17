"""
Analysis Agent - Specialized agent for data analysis and insights generation.

This agent handles complex data analysis tasks including statistical analysis,
pattern recognition, anomaly detection, and predictive modeling.
"""

import asyncio
import logging
import numpy as np
import json
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import statistics

from ..orchestrator import BaseAgent, AgentMessage, AgentStatus

logger = logging.getLogger(__name__)


@dataclass
class AnalysisResult:
    """Structure for analysis results."""
    analysis_type: str
    data_points: int
    insights: List[str]
    metrics: Dict[str, Any]
    anomalies: List[Dict[str, Any]]
    predictions: Optional[Dict[str, Any]] = None
    confidence: float = 0.0
    processing_time: float = 0.0


class AnalysisAgent(BaseAgent):
    """
    Agent specialized in data analysis and insights generation.
    
    Capabilities:
    - Statistical analysis
    - Pattern recognition
    - Anomaly detection
    - Predictive modeling
    - Trend analysis
    - Risk assessment
    - Performance analysis
    """
    
    def __init__(
        self,
        agent_id: str = "analysis_agent",
        anomaly_threshold: float = 2.5,
        min_data_points: int = 10
    ):
        """
        Initialize analysis agent.
        
        Args:
            agent_id: Unique identifier for the agent
            anomaly_threshold: Standard deviations for anomaly detection
            min_data_points: Minimum data points required for analysis
        """
        super().__init__(
            agent_id=agent_id,
            capabilities=[
                "statistical_analysis",
                "pattern_recognition",
                "anomaly_detection",
                "predictive_modeling",
                "trend_analysis",
                "risk_assessment",
                "performance_analysis",
                "correlation_analysis",
                "time_series_analysis"
            ]
        )
        self.anomaly_threshold = anomaly_threshold
        self.min_data_points = min_data_points
        self.analysis_cache: Dict[str, AnalysisResult] = {}
        
    async def handle_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Handle incoming analysis requests.
        
        Args:
            message: Incoming message with analysis request
            
        Returns:
            Response with analysis results
        """
        start_time = datetime.utcnow()
        self.status = AgentStatus.BUSY
        self.metrics["messages_processed"] += 1
        
        try:
            message_type = message.message_type
            payload = message.payload
            
            if message_type == "analyze_data":
                result = await self._handle_data_analysis(payload)
            elif message_type == "detect_anomalies":
                result = await self._handle_anomaly_detection(payload)
            elif message_type == "predict_trends":
                result = await self._handle_trend_prediction(payload)
            elif message_type == "risk_assessment":
                result = await self._handle_risk_assessment(payload)
            elif message_type == "performance_analysis":
                result = await self._handle_performance_analysis(payload)
            elif message_type == "consensus_query":
                result = await self._handle_consensus_query(payload)
            else:
                result = {
                    "error": f"Unknown message type: {message_type}",
                    "supported_types": [
                        "analyze_data",
                        "detect_anomalies",
                        "predict_trends",
                        "risk_assessment",
                        "performance_analysis"
                    ]
                }
                
            # Calculate processing time
            processing_time = (datetime.utcnow() - start_time).total_seconds()
            self.metrics["total_processing_time"] += processing_time
            
            # Create response
            response = AgentMessage(
                sender=self.agent_id,
                recipient=message.sender,
                message_type=f"{message_type}_response",
                payload={
                    "result": result,
                    "processing_time": processing_time,
                    "timestamp": datetime.utcnow().isoformat()
                },
                correlation_id=message.correlation_id
            )
            
            self.status = AgentStatus.IDLE
            return response
            
        except Exception as e:
            logger.error(f"Error handling message: {e}")
            self.metrics["errors"] += 1
            self.status = AgentStatus.ERROR
            
            return AgentMessage(
                sender=self.agent_id,
                recipient=message.sender,
                message_type="error",
                payload={
                    "error": str(e),
                    "original_message_type": message.message_type
                },
                correlation_id=message.correlation_id
            )
            
    async def _handle_data_analysis(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform comprehensive data analysis.
        
        Args:
            payload: Analysis request parameters
            
        Returns:
            Analysis results
        """
        data = payload.get("data", [])
        analysis_types = payload.get("types", ["statistical", "pattern"])
        
        if len(data) < self.min_data_points:
            return {
                "error": f"Insufficient data points. Required: {self.min_data_points}, Got: {len(data)}"
            }
            
        results = {
            "data_points": len(data),
            "analyses": {},
            "insights": [],
            "recommendations": []
        }
        
        # Perform requested analyses
        if "statistical" in analysis_types:
            results["analyses"]["statistical"] = await self._statistical_analysis(data)
            
        if "pattern" in analysis_types:
            results["analyses"]["pattern"] = await self._pattern_recognition(data)
            
        if "correlation" in analysis_types:
            results["analyses"]["correlation"] = await self._correlation_analysis(data)
            
        if "time_series" in analysis_types:
            results["analyses"]["time_series"] = await self._time_series_analysis(data)
            
        # Generate insights
        results["insights"] = self._generate_insights(results["analyses"])
        
        # Generate recommendations
        results["recommendations"] = self._generate_recommendations(results["analyses"])
        
        return results
        
    async def _handle_anomaly_detection(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect anomalies in data.
        
        Args:
            payload: Anomaly detection parameters
            
        Returns:
            Detected anomalies
        """
        data = payload.get("data", [])
        sensitivity = payload.get("sensitivity", self.anomaly_threshold)
        context_window = payload.get("context_window", 10)
        
        if len(data) < self.min_data_points:
            return {"anomalies": [], "error": "Insufficient data"}
            
        # Convert to numpy array for analysis
        values = np.array([float(d) if isinstance(d, (int, float)) else 0 for d in data])
        
        # Calculate statistics
        mean = np.mean(values)
        std = np.std(values)
        
        # Detect anomalies using z-score
        anomalies = []
        for i, value in enumerate(values):
            z_score = abs((value - mean) / std) if std > 0 else 0
            
            if z_score > sensitivity:
                # Get context
                context_start = max(0, i - context_window)
                context_end = min(len(values), i + context_window + 1)
                context = values[context_start:context_end].tolist()
                
                anomalies.append({
                    "index": i,
                    "value": float(value),
                    "z_score": float(z_score),
                    "deviation": float(value - mean),
                    "context": context,
                    "severity": "high" if z_score > sensitivity * 1.5 else "medium"
                })
                
        # Detect pattern anomalies
        pattern_anomalies = await self._detect_pattern_anomalies(values)
        anomalies.extend(pattern_anomalies)
        
        return {
            "anomalies": anomalies,
            "total_detected": len(anomalies),
            "statistics": {
                "mean": float(mean),
                "std": float(std),
                "threshold": sensitivity
            },
            "anomaly_rate": len(anomalies) / len(data) if data else 0
        }
        
    async def _handle_trend_prediction(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict future trends based on historical data.
        
        Args:
            payload: Trend prediction parameters
            
        Returns:
            Trend predictions
        """
        data = payload.get("data", [])
        horizon = payload.get("horizon", 10)
        confidence_level = payload.get("confidence_level", 0.95)
        
        if len(data) < self.min_data_points:
            return {"error": "Insufficient data for prediction"}
            
        values = np.array([float(d) if isinstance(d, (int, float)) else 0 for d in data])
        
        # Simple linear regression for trend
        x = np.arange(len(values))
        coefficients = np.polyfit(x, values, 1)
        trend_line = np.poly1d(coefficients)
        
        # Generate predictions
        future_x = np.arange(len(values), len(values) + horizon)
        predictions = trend_line(future_x)
        
        # Calculate confidence intervals
        residuals = values - trend_line(x)
        std_error = np.std(residuals)
        confidence_interval = std_error * 1.96  # 95% confidence
        
        # Detect trend direction and strength
        trend_direction = "increasing" if coefficients[0] > 0 else "decreasing"
        trend_strength = abs(coefficients[0]) / np.mean(values) if np.mean(values) != 0 else 0
        
        return {
            "predictions": predictions.tolist(),
            "trend": {
                "direction": trend_direction,
                "strength": float(trend_strength),
                "slope": float(coefficients[0])
            },
            "confidence_intervals": {
                "lower": (predictions - confidence_interval).tolist(),
                "upper": (predictions + confidence_interval).tolist()
            },
            "model_metrics": {
                "r_squared": float(np.corrcoef(x, values)[0, 1] ** 2),
                "std_error": float(std_error)
            },
            "insights": [
                f"Trend is {trend_direction} with {trend_strength:.2%} strength",
                f"Expected change: {coefficients[0]:.2f} per period",
                f"Confidence level: {confidence_level:.0%}"
            ]
        }
        
    async def _handle_risk_assessment(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess risks based on data analysis.
        
        Args:
            payload: Risk assessment parameters
            
        Returns:
            Risk assessment results
        """
        data = payload.get("data", {})
        risk_factors = payload.get("risk_factors", [])
        thresholds = payload.get("thresholds", {})
        
        risk_assessment = {
            "overall_risk": "low",
            "risk_score": 0.0,
            "risk_factors": {},
            "mitigation_strategies": [],
            "alerts": []
        }
        
        total_risk_score = 0.0
        risk_count = 0
        
        # Analyze each risk factor
        for factor in risk_factors:
            factor_data = data.get(factor, [])
            if not factor_data:
                continue
                
            # Calculate risk metrics
            if isinstance(factor_data, list) and factor_data:
                values = [float(v) if isinstance(v, (int, float)) else 0 for v in factor_data]
                volatility = np.std(values) / np.mean(values) if np.mean(values) != 0 else 0
                max_drawdown = self._calculate_max_drawdown(values)
                
                # Determine risk level
                threshold = thresholds.get(factor, 0.5)
                risk_level = "high" if volatility > threshold else "medium" if volatility > threshold * 0.5 else "low"
                risk_score = min(1.0, volatility / threshold) if threshold > 0 else 0
                
                risk_assessment["risk_factors"][factor] = {
                    "risk_level": risk_level,
                    "risk_score": float(risk_score),
                    "volatility": float(volatility),
                    "max_drawdown": float(max_drawdown),
                    "threshold": threshold
                }
                
                total_risk_score += risk_score
                risk_count += 1
                
                # Generate alerts
                if risk_level == "high":
                    risk_assessment["alerts"].append({
                        "factor": factor,
                        "severity": "high",
                        "message": f"High risk detected in {factor}: volatility {volatility:.2%}"
                    })
                    
        # Calculate overall risk
        if risk_count > 0:
            avg_risk_score = total_risk_score / risk_count
            risk_assessment["risk_score"] = float(avg_risk_score)
            
            if avg_risk_score > 0.7:
                risk_assessment["overall_risk"] = "high"
            elif avg_risk_score > 0.4:
                risk_assessment["overall_risk"] = "medium"
            else:
                risk_assessment["overall_risk"] = "low"
                
        # Generate mitigation strategies
        risk_assessment["mitigation_strategies"] = self._generate_mitigation_strategies(
            risk_assessment["risk_factors"]
        )
        
        return risk_assessment
        
    async def _handle_performance_analysis(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze performance metrics.
        
        Args:
            payload: Performance analysis parameters
            
        Returns:
            Performance analysis results
        """
        metrics = payload.get("metrics", {})
        benchmarks = payload.get("benchmarks", {})
        time_period = payload.get("time_period", "daily")
        
        analysis = {
            "performance_score": 0.0,
            "metrics_analysis": {},
            "benchmark_comparison": {},
            "strengths": [],
            "weaknesses": [],
            "optimization_opportunities": []
        }
        
        total_score = 0.0
        metric_count = 0
        
        # Analyze each metric
        for metric_name, metric_data in metrics.items():
            if isinstance(metric_data, list) and metric_data:
                values = [float(v) if isinstance(v, (int, float)) else 0 for v in metric_data]
                
                metric_analysis = {
                    "mean": float(np.mean(values)),
                    "median": float(np.median(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "trend": "improving" if values[-1] > values[0] else "declining",
                    "consistency": 1 - (np.std(values) / np.mean(values)) if np.mean(values) != 0 else 0
                }
                
                # Compare with benchmark
                if metric_name in benchmarks:
                    benchmark = benchmarks[metric_name]
                    performance_ratio = metric_analysis["mean"] / benchmark if benchmark != 0 else 1
                    metric_analysis["vs_benchmark"] = float(performance_ratio)
                    metric_analysis["benchmark_status"] = "exceeding" if performance_ratio > 1 else "below"
                    
                    total_score += performance_ratio
                    metric_count += 1
                    
                    # Identify strengths and weaknesses
                    if performance_ratio > 1.1:
                        analysis["strengths"].append(f"{metric_name}: {performance_ratio:.1%} above benchmark")
                    elif performance_ratio < 0.9:
                        analysis["weaknesses"].append(f"{metric_name}: {(1-performance_ratio):.1%} below benchmark")
                        
                analysis["metrics_analysis"][metric_name] = metric_analysis
                
        # Calculate overall performance score
        if metric_count > 0:
            analysis["performance_score"] = float(total_score / metric_count)
            
        # Generate optimization opportunities
        analysis["optimization_opportunities"] = self._identify_optimization_opportunities(
            analysis["metrics_analysis"]
        )
        
        return analysis
        
    async def _handle_consensus_query(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle consensus query from orchestrator.
        
        Args:
            payload: Consensus query parameters
            
        Returns:
            Agent's analytical decision
        """
        data = payload.get("data", {})
        query_type = payload.get("type", "")
        
        # Perform analysis to inform decision
        analysis_result = await self._handle_data_analysis({
            "data": data.get("values", []),
            "types": ["statistical", "pattern"]
        })
        
        # Make decision based on analysis
        insights = analysis_result.get("insights", [])
        
        # Simple decision logic based on analysis
        positive_indicators = sum(1 for insight in insights if "positive" in insight.lower() or "increasing" in insight.lower())
        negative_indicators = sum(1 for insight in insights if "negative" in insight.lower() or "decreasing" in insight.lower())
        
        if positive_indicators > negative_indicators:
            decision = "approve"
            confidence = min(0.9, positive_indicators / (positive_indicators + negative_indicators + 1))
        else:
            decision = "reject"
            confidence = min(0.9, negative_indicators / (positive_indicators + negative_indicators + 1))
            
        return {
            "decision": decision,
            "confidence": confidence,
            "analysis": analysis_result,
            "reasoning": f"Based on {len(insights)} analytical insights"
        }
        
    async def _statistical_analysis(self, data: List[Any]) -> Dict[str, Any]:
        """Perform statistical analysis on data."""
        values = [float(d) if isinstance(d, (int, float)) else 0 for d in data]
        
        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "mode": float(statistics.mode(values)) if values else 0,
            "std_dev": float(np.std(values)),
            "variance": float(np.var(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "range": float(np.max(values) - np.min(values)),
            "quartiles": {
                "q1": float(np.percentile(values, 25)),
                "q2": float(np.percentile(values, 50)),
                "q3": float(np.percentile(values, 75))
            },
            "skewness": float(self._calculate_skewness(values)),
            "kurtosis": float(self._calculate_kurtosis(values))
        }
        
    async def _pattern_recognition(self, data: List[Any]) -> Dict[str, Any]:
        """Identify patterns in data."""
        values = [float(d) if isinstance(d, (int, float)) else 0 for d in data]
        
        patterns = {
            "trends": [],
            "cycles": [],
            "seasonality": False,
            "outliers": []
        }
        
        # Detect trends
        if len(values) > 2:
            if all(values[i] <= values[i+1] for i in range(len(values)-1)):
                patterns["trends"].append("monotonic_increasing")
            elif all(values[i] >= values[i+1] for i in range(len(values)-1)):
                patterns["trends"].append("monotonic_decreasing")
            elif values[-1] > values[0]:
                patterns["trends"].append("overall_increasing")
            else:
                patterns["trends"].append("overall_decreasing")
                
        # Detect cycles (simplified)
        if len(values) > 10:
            # Check for repeating patterns
            pattern_length = min(len(values) // 3, 20)
            for length in range(3, pattern_length):
                if self._check_cyclic_pattern(values, length):
                    patterns["cycles"].append({"period": length})
                    patterns["seasonality"] = True
                    break
                    
        return patterns
        
    async def _correlation_analysis(self, data: List[Any]) -> Dict[str, Any]:
        """Analyze correlations in multi-dimensional data."""
        # Simplified for single dimension
        values = [float(d) if isinstance(d, (int, float)) else 0 for d in data]
        
        # Auto-correlation
        lag_1_corr = np.corrcoef(values[:-1], values[1:])[0, 1] if len(values) > 1 else 0
        
        return {
            "autocorrelation": {
                "lag_1": float(lag_1_corr),
                "interpretation": "strong" if abs(lag_1_corr) > 0.7 else "moderate" if abs(lag_1_corr) > 0.3 else "weak"
            }
        }
        
    async def _time_series_analysis(self, data: List[Any]) -> Dict[str, Any]:
        """Perform time series analysis."""
        values = [float(d) if isinstance(d, (int, float)) else 0 for d in data]
        
        # Moving averages
        window_size = min(5, len(values) // 2)
        moving_avg = []
        for i in range(window_size, len(values)):
            avg = np.mean(values[i-window_size:i])
            moving_avg.append(float(avg))
            
        return {
            "moving_average": moving_avg,
            "window_size": window_size,
            "volatility": float(np.std(values)),
            "momentum": float(values[-1] - values[-min(10, len(values))]) if len(values) > 1 else 0
        }
        
    async def _detect_pattern_anomalies(self, values: np.ndarray) -> List[Dict[str, Any]]:
        """Detect anomalies in patterns."""
        anomalies = []
        
        # Check for sudden changes in trend
        if len(values) > 3:
            for i in range(2, len(values)):
                prev_change = values[i-1] - values[i-2]
                curr_change = values[i] - values[i-1]
                
                if prev_change != 0:
                    change_ratio = abs(curr_change / prev_change)
                    if change_ratio > 5:  # Sudden change threshold
                        anomalies.append({
                            "index": i,
                            "type": "pattern_break",
                            "value": float(values[i]),
                            "severity": "high" if change_ratio > 10 else "medium",
                            "description": "Sudden pattern change detected"
                        })
                        
        return anomalies
        
    def _calculate_max_drawdown(self, values: List[float]) -> float:
        """Calculate maximum drawdown."""
        if not values:
            return 0.0
            
        peak = values[0]
        max_drawdown = 0.0
        
        for value in values:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak if peak != 0 else 0
            max_drawdown = max(max_drawdown, drawdown)
            
        return max_drawdown
        
    def _calculate_skewness(self, values: List[float]) -> float:
        """Calculate skewness of distribution."""
        if len(values) < 3:
            return 0.0
            
        mean = np.mean(values)
        std = np.std(values)
        if std == 0:
            return 0.0
            
        skew = np.mean(((values - mean) / std) ** 3)
        return skew
        
    def _calculate_kurtosis(self, values: List[float]) -> float:
        """Calculate kurtosis of distribution."""
        if len(values) < 4:
            return 0.0
            
        mean = np.mean(values)
        std = np.std(values)
        if std == 0:
            return 0.0
            
        kurt = np.mean(((values - mean) / std) ** 4) - 3
        return kurt
        
    def _check_cyclic_pattern(self, values: List[float], period: int) -> bool:
        """Check if data exhibits cyclic pattern with given period."""
        if len(values) < period * 2:
            return False
            
        # Compare segments
        segments = []
        for i in range(0, len(values) - period, period):
            segments.append(values[i:i+period])
            
        if len(segments) < 2:
            return False
            
        # Check correlation between segments
        correlations = []
        for i in range(len(segments) - 1):
            if len(segments[i]) == len(segments[i+1]):
                corr = np.corrcoef(segments[i], segments[i+1])[0, 1]
                correlations.append(corr)
                
        # Pattern exists if average correlation is high
        return np.mean(correlations) > 0.7 if correlations else False
        
    def _generate_insights(self, analyses: Dict[str, Any]) -> List[str]:
        """Generate insights from analyses."""
        insights = []
        
        # Statistical insights
        if "statistical" in analyses:
            stats = analyses["statistical"]
            if stats["skewness"] > 1:
                insights.append("Data shows significant positive skew")
            elif stats["skewness"] < -1:
                insights.append("Data shows significant negative skew")
                
            if stats["std_dev"] / stats["mean"] > 0.5:
                insights.append("High variability detected in data")
                
        # Pattern insights
        if "pattern" in analyses:
            patterns = analyses["pattern"]
            if patterns["trends"]:
                insights.append(f"Trend detected: {patterns['trends'][0]}")
            if patterns["seasonality"]:
                insights.append("Seasonal patterns identified")
                
        return insights
        
    def _generate_recommendations(self, analyses: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on analyses."""
        recommendations = []
        
        # Based on statistical analysis
        if "statistical" in analyses:
            stats = analyses["statistical"]
            if stats["std_dev"] / stats["mean"] > 0.5:
                recommendations.append("Consider implementing volatility controls")
                
        # Based on patterns
        if "pattern" in analyses:
            patterns = analyses["pattern"]
            if "overall_increasing" in patterns.get("trends", []):
                recommendations.append("Trend is positive - consider scaling operations")
            elif "overall_decreasing" in patterns.get("trends", []):
                recommendations.append("Declining trend detected - review and optimize")
                
        return recommendations
        
    def _generate_mitigation_strategies(self, risk_factors: Dict[str, Any]) -> List[str]:
        """Generate risk mitigation strategies."""
        strategies = []
        
        for factor, assessment in risk_factors.items():
            if assessment["risk_level"] == "high":
                strategies.append(f"Implement immediate controls for {factor}")
                strategies.append(f"Set up real-time monitoring for {factor}")
            elif assessment["risk_level"] == "medium":
                strategies.append(f"Enhance monitoring for {factor}")
                
        strategies.append("Establish risk thresholds and automated alerts")
        strategies.append("Develop contingency plans for high-risk scenarios")
        
        return strategies
        
    def _identify_optimization_opportunities(self, metrics: Dict[str, Any]) -> List[str]:
        """Identify optimization opportunities from metrics."""
        opportunities = []
        
        for metric_name, analysis in metrics.items():
            if "consistency" in analysis and analysis["consistency"] < 0.7:
                opportunities.append(f"Improve consistency in {metric_name}")
                
            if "vs_benchmark" in analysis and analysis["vs_benchmark"] < 0.9:
                opportunities.append(f"Optimize {metric_name} to meet benchmark")
                
            if analysis.get("trend") == "declining":
                opportunities.append(f"Reverse declining trend in {metric_name}")
                
        return opportunities