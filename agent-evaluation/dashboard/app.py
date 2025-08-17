"""
Agent Evaluation Dashboard - Streamlit-based real-time metrics dashboard.

This dashboard provides comprehensive monitoring and analysis of AI agent performance,
costs, accuracy metrics, and system health with interactive visualizations.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import asyncio
from datetime import datetime, timedelta
from typing import Dict, Any, List
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from agent_evaluation.metrics.performance_metrics import PerformanceCollector
from agent_evaluation.metrics.cost_metrics import CostTracker
from agent_evaluation.metrics.accuracy_metrics import AccuracyTracker

# Configure Streamlit page
st.set_page_config(
    page_title="AI Agent Evaluation Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .alert-high {
        background-color: #ffebee;
        border-left: 4px solid #f44336;
    }
    .alert-medium {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
    }
    .alert-low {
        background-color: #e8f5e8;
        border-left: 4px solid #4caf50;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: #fafafa;
        border-radius: 10px 10px 0px 0px;
        padding-left: 20px;
        padding-right: 20px;
    }
</style>
""", unsafe_allow_html=True)


class DashboardApp:
    """Main dashboard application class."""
    
    def __init__(self):
        """Initialize dashboard components."""
        self.performance_collector = None
        self.cost_tracker = None
        self.accuracy_tracker = None
        self._init_components()
        
    def _init_components(self):
        """Initialize metrics collectors."""
        try:
            self.performance_collector = PerformanceCollector(enable_persistence=True)
            self.cost_tracker = CostTracker(enable_persistence=True)
            # Initialize with mock data for demonstration
            self._generate_mock_data()
            
        except Exception as e:
            st.error(f"Failed to initialize dashboard components: {e}")
            
    def _generate_mock_data(self):
        """Generate mock data for demonstration."""
        import random
        
        # Mock agents
        agents = ["research_agent", "analysis_agent", "trading_agent", "validator_agent"]
        models = ["gpt-4", "gpt-3.5-turbo", "claude-3-sonnet", "claude-3-haiku"]
        
        current_time = time.time()
        
        # Generate mock performance data
        for i in range(100):
            timestamp = current_time - (i * 60)  # Every minute for last 100 minutes
            
            for agent_id in agents:
                request_id = f"req_{agent_id}_{i}"
                
                # Record request start and end
                self.performance_collector.record_request_start(agent_id, request_id)
                
                # Simulate processing time
                latency = random.uniform(0.1, 2.0)
                success = random.random() > 0.05  # 95% success rate
                tokens_used = random.randint(100, 1000)
                
                # Record completion
                self.performance_collector.record_request_end(
                    agent_id, request_id, success=success, tokens_used=tokens_used
                )
                
                # Record cost
                model = random.choice(models)
                input_tokens = random.randint(50, 500)
                output_tokens = random.randint(20, 200)
                
                self.cost_tracker.record_usage(
                    agent_id=agent_id,
                    model_name=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    request_id=request_id,
                    success=success,
                    cached=random.random() < 0.2  # 20% cache hit rate
                )
                
    def run(self):
        """Run the dashboard application."""
        st.title("🤖 AI Agent Evaluation Dashboard")
        st.markdown("Real-time monitoring and analysis of AI agent performance, costs, and accuracy")
        
        # Sidebar controls
        self._render_sidebar()
        
        # Main dashboard tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Overview", 
            "⚡ Performance", 
            "💰 Cost Analysis", 
            "🎯 Accuracy & Quality",
            "⚙️ Configuration"
        ])
        
        with tab1:
            self._render_overview()
            
        with tab2:
            self._render_performance()
            
        with tab3:
            self._render_cost_analysis()
            
        with tab4:
            self._render_accuracy()
            
        with tab5:
            self._render_configuration()
            
    def _render_sidebar(self):
        """Render sidebar controls."""
        st.sidebar.title("Dashboard Controls")
        
        # Time range selector
        time_range = st.sidebar.selectbox(
            "Time Range",
            ["Last Hour", "Last 6 Hours", "Last 24 Hours", "Last Week"],
            index=2
        )
        
        # Agent filter
        all_metrics = self.performance_collector.get_all_metrics()
        agent_ids = list(all_metrics.keys())
        
        selected_agents = st.sidebar.multiselect(
            "Filter Agents",
            agent_ids,
            default=agent_ids[:4] if len(agent_ids) > 4 else agent_ids
        )
        
        # Auto-refresh
        auto_refresh = st.sidebar.checkbox("Auto Refresh (30s)", value=True)
        
        if auto_refresh:
            st.sidebar.write("Last updated:", datetime.now().strftime("%H:%M:%S"))
            time.sleep(1)
            st.rerun()
            
        # Manual refresh button
        if st.sidebar.button("🔄 Refresh Now"):
            st.rerun()
            
        # Store selections in session state
        st.session_state.time_range = time_range
        st.session_state.selected_agents = selected_agents
        
    def _render_overview(self):
        """Render overview dashboard."""
        st.header("System Overview")
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        all_metrics = self.performance_collector.get_all_metrics()
        cost_summary = self.cost_tracker.get_cost_summary()
        
        # Calculate aggregate metrics
        total_requests = sum(m.throughput.total_requests for m in all_metrics.values())
        avg_latency = sum(m.latency.mean for m in all_metrics.values()) / len(all_metrics) if all_metrics else 0
        total_cost = cost_summary["total_cost"]
        avg_error_rate = sum(m.error_rate for m in all_metrics.values()) / len(all_metrics) if all_metrics else 0
        
        with col1:
            st.metric(
                label="Total Requests",
                value=f"{total_requests:,}",
                delta=f"+{total_requests // 10}" if total_requests > 0 else None
            )
            
        with col2:
            st.metric(
                label="Avg Latency",
                value=f"{avg_latency:.2f}s",
                delta=f"-0.1s" if avg_latency > 0 else None,
                delta_color="inverse"
            )
            
        with col3:
            st.metric(
                label="Total Cost",
                value=f"${total_cost:.2f}",
                delta=f"+${total_cost * 0.1:.2f}"
            )
            
        with col4:
            st.metric(
                label="Error Rate",
                value=f"{avg_error_rate:.1%}",
                delta=f"-{avg_error_rate * 0.1:.1%}" if avg_error_rate > 0 else None,
                delta_color="inverse"
            )
            
        # Charts row
        col1, col2 = st.columns(2)
        
        with col1:
            self._render_throughput_chart()
            
        with col2:
            self._render_cost_breakdown_chart()
            
        # Alerts section
        self._render_alerts()
        
        # Agent status table
        st.subheader("Agent Status")
        self._render_agent_status_table()
        
    def _render_performance(self):
        """Render performance analysis dashboard."""
        st.header("Performance Analysis")
        
        selected_agents = st.session_state.get("selected_agents", [])
        
        if not selected_agents:
            st.warning("Please select agents in the sidebar")
            return
            
        # Performance metrics summary
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Latency Distribution")
            self._render_latency_distribution(selected_agents)
            
        with col2:
            st.subheader("Throughput Trends")
            self._render_throughput_trends(selected_agents)
            
        # Detailed performance table
        st.subheader("Detailed Performance Metrics")
        self._render_performance_table(selected_agents)
        
        # Performance insights
        st.subheader("Performance Insights")
        self._render_performance_insights(selected_agents)
        
    def _render_cost_analysis(self):
        """Render cost analysis dashboard."""
        st.header("Cost Analysis")
        
        # Cost summary
        col1, col2, col3 = st.columns(3)
        
        daily_cost = self.cost_tracker.get_daily_cost()
        cost_summary = self.cost_tracker.get_cost_summary()
        
        with col1:
            st.metric("Today's Cost", f"${daily_cost:.2f}")
            
        with col2:
            st.metric("Avg Cost/Request", f"${cost_summary['average_cost_per_request']:.4f}")
            
        with col3:
            st.metric("Tokens Used", f"{cost_summary['total_tokens']:,}")
            
        # Cost breakdown charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Cost by Agent")
            self._render_cost_by_agent()
            
        with col2:
            st.subheader("Cost by Model")
            self._render_cost_by_model()
            
        # Cost optimization recommendations
        st.subheader("Cost Optimization Recommendations")
        self._render_cost_recommendations()
        
        # Model comparison
        st.subheader("Model Cost Comparison")
        self._render_model_comparison()
        
    def _render_accuracy(self):
        """Render accuracy and quality dashboard."""
        st.header("Accuracy & Quality Metrics")
        
        # Placeholder for accuracy metrics
        st.info("Accuracy metrics would be displayed here in a full implementation")
        
        # Mock accuracy data
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Overall Accuracy", "85.4%", "+2.1%")
            
        with col2:
            st.metric("Task Completion Rate", "92.1%", "+1.5%")
            
        with col3:
            st.metric("Quality Score", "8.7/10", "+0.3")
            
        # Quality trends chart
        st.subheader("Quality Trends")
        self._render_quality_trends()
        
    def _render_configuration(self):
        """Render configuration dashboard."""
        st.header("Dashboard Configuration")
        
        # Cost settings
        st.subheader("Cost Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            daily_budget = st.number_input("Daily Budget ($)", value=1000.0, min_value=0.0)
            if st.button("Update Budget"):
                self.cost_tracker.daily_budget = daily_budget
                st.success("Budget updated!")
                
        with col2:
            # Agent cost limits
            st.write("Agent Cost Limits")
            all_metrics = self.performance_collector.get_all_metrics()
            
            for agent_id in all_metrics.keys():
                limit = st.number_input(f"{agent_id} limit ($)", value=100.0, min_value=0.0, key=f"limit_{agent_id}")
                if st.button(f"Set {agent_id} limit", key=f"btn_{agent_id}"):
                    self.cost_tracker.set_cost_limit(agent_id, limit)
                    st.success(f"Limit set for {agent_id}")
                    
        # Model pricing
        st.subheader("Model Pricing Configuration")
        
        # Display current pricing
        pricing_df = pd.DataFrame([
            {
                "Model": pricing.model_name,
                "Provider": pricing.provider,
                "Input Cost ($/1K tokens)": pricing.input_cost_per_1k_tokens,
                "Output Cost ($/1K tokens)": pricing.output_cost_per_1k_tokens
            }
            for pricing in self.cost_tracker.model_pricing.values()
        ])
        
        st.dataframe(pricing_df, use_container_width=True)
        
    def _render_throughput_chart(self):
        """Render throughput over time chart."""
        st.subheader("Requests per Minute")
        
        # Generate mock time series data
        now = datetime.now()
        times = [now - timedelta(minutes=i) for i in range(60, 0, -1)]
        
        # Mock throughput data
        import random
        throughput_data = []
        
        all_metrics = self.performance_collector.get_all_metrics()
        
        for agent_id in all_metrics.keys():
            agent_throughput = [random.randint(5, 25) for _ in times]
            throughput_data.append({
                "Agent": agent_id,
                "Time": times,
                "Requests": agent_throughput
            })
            
        # Create chart
        fig = go.Figure()
        
        for agent_data in throughput_data:
            fig.add_trace(go.Scatter(
                x=agent_data["Time"],
                y=agent_data["Requests"],
                mode='lines+markers',
                name=agent_data["Agent"],
                line=dict(width=2)
            ))
            
        fig.update_layout(
            height=400,
            showlegend=True,
            xaxis_title="Time",
            yaxis_title="Requests per Minute"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    def _render_cost_breakdown_chart(self):
        """Render cost breakdown pie chart."""
        st.subheader("Cost Breakdown by Agent")
        
        cost_summary = self.cost_tracker.get_cost_summary(group_by="agent")
        breakdown = cost_summary.get("breakdown", {})
        
        if breakdown:
            agents = list(breakdown.keys())
            costs = [breakdown[agent]["cost"] for agent in agents]
            
            fig = px.pie(
                values=costs,
                names=agents,
                title="Cost Distribution"
            )
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No cost data available")
            
    def _render_alerts(self):
        """Render system alerts."""
        st.subheader("System Alerts")
        
        # Mock alerts
        alerts = [
            {"type": "warning", "message": "High latency detected for research_agent", "time": "2 minutes ago"},
            {"type": "info", "message": "Daily budget at 75% usage", "time": "5 minutes ago"},
            {"type": "success", "message": "All agents operating normally", "time": "10 minutes ago"}
        ]
        
        for alert in alerts[:3]:  # Show only recent alerts
            alert_class = {
                "warning": "alert-medium",
                "error": "alert-high",
                "info": "alert-low",
                "success": "alert-low"
            }.get(alert["type"], "alert-low")
            
            st.markdown(f"""
            <div class="metric-card {alert_class}">
                <strong>{alert["type"].upper()}:</strong> {alert["message"]} <br>
                <small>{alert["time"]}</small>
            </div>
            """, unsafe_allow_html=True)
            
    def _render_agent_status_table(self):
        """Render agent status table."""
        all_metrics = self.performance_collector.get_all_metrics()
        
        if not all_metrics:
            st.info("No agent data available")
            return
            
        # Prepare data for table
        table_data = []
        
        for agent_id, metrics in all_metrics.items():
            table_data.append({
                "Agent": agent_id,
                "Status": "🟢 Online" if metrics.availability > 0.9 else "🟡 Warning" if metrics.availability > 0.7 else "🔴 Offline",
                "Requests": metrics.throughput.total_requests,
                "Avg Latency": f"{metrics.latency.mean:.2f}s",
                "Error Rate": f"{metrics.error_rate:.1%}",
                "Availability": f"{metrics.availability:.1%}",
                "CPU": f"{metrics.resources.cpu_percent:.1f}%",
                "Memory": f"{metrics.resources.memory_mb:.0f}MB"
            })
            
        df = pd.DataFrame(table_data)
        st.dataframe(df, use_container_width=True)
        
    def _render_latency_distribution(self, selected_agents: List[str]):
        """Render latency distribution chart."""
        all_metrics = self.performance_collector.get_all_metrics()
        
        # Prepare data
        latency_data = []
        
        for agent_id in selected_agents:
            if agent_id in all_metrics:
                metrics = all_metrics[agent_id]
                latency_data.append({
                    "Agent": agent_id,
                    "P50": metrics.latency.p50,
                    "P95": metrics.latency.p95,
                    "P99": metrics.latency.p99,
                    "Mean": metrics.latency.mean
                })
                
        if latency_data:
            df = pd.DataFrame(latency_data)
            
            fig = go.Figure()
            
            for metric in ["P50", "P95", "P99", "Mean"]:
                fig.add_trace(go.Bar(
                    name=metric,
                    x=df["Agent"],
                    y=df[metric],
                    text=[f"{val:.3f}s" for val in df[metric]],
                    textposition='auto'
                ))
                
            fig.update_layout(
                height=400,
                barmode='group',
                yaxis_title="Latency (seconds)",
                xaxis_title="Agent"
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No latency data available for selected agents")
            
    def _render_throughput_trends(self, selected_agents: List[str]):
        """Render throughput trends chart."""
        all_metrics = self.performance_collector.get_all_metrics()
        
        # Mock time series data
        import random
        now = datetime.now()
        times = [now - timedelta(hours=i) for i in range(24, 0, -1)]
        
        fig = go.Figure()
        
        for agent_id in selected_agents:
            if agent_id in all_metrics:
                # Generate mock throughput data
                throughput = [random.uniform(0.5, 5.0) for _ in times]
                
                fig.add_trace(go.Scatter(
                    x=times,
                    y=throughput,
                    mode='lines+markers',
                    name=agent_id,
                    line=dict(width=2)
                ))
                
        fig.update_layout(
            height=400,
            xaxis_title="Time",
            yaxis_title="Requests per Second"
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
    def _render_performance_table(self, selected_agents: List[str]):
        """Render detailed performance metrics table."""
        all_metrics = self.performance_collector.get_all_metrics()
        
        table_data = []
        
        for agent_id in selected_agents:
            if agent_id in all_metrics:
                metrics = all_metrics[agent_id]
                table_data.append({
                    "Agent": agent_id,
                    "Total Requests": metrics.throughput.total_requests,
                    "RPS": f"{metrics.throughput.requests_per_second:.2f}",
                    "Mean Latency": f"{metrics.latency.mean:.3f}s",
                    "P95 Latency": f"{metrics.latency.p95:.3f}s",
                    "P99 Latency": f"{metrics.latency.p99:.3f}s",
                    "Error Rate": f"{metrics.error_rate:.2%}",
                    "Availability": f"{metrics.availability:.2%}"
                })
                
        if table_data:
            df = pd.DataFrame(table_data)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No performance data available")
            
    def _render_performance_insights(self, selected_agents: List[str]):
        """Render performance insights and recommendations."""
        all_metrics = self.performance_collector.get_all_metrics()
        
        insights = []
        
        for agent_id in selected_agents:
            if agent_id in all_metrics:
                metrics = all_metrics[agent_id]
                
                # High latency check
                if metrics.latency.p95 > 2.0:
                    insights.append({
                        "type": "warning",
                        "agent": agent_id,
                        "message": f"High P95 latency ({metrics.latency.p95:.2f}s) detected",
                        "recommendation": "Consider optimizing prompts or switching to a faster model"
                    })
                    
                # Low throughput check
                if metrics.throughput.requests_per_second < 0.5:
                    insights.append({
                        "type": "info",
                        "agent": agent_id,
                        "message": f"Low throughput ({metrics.throughput.requests_per_second:.2f} RPS)",
                        "recommendation": "Monitor for capacity constraints or bottlenecks"
                    })
                    
        if insights:
            for insight in insights:
                icon = "⚠️" if insight["type"] == "warning" else "ℹ️"
                st.write(f"{icon} **{insight['agent']}**: {insight['message']}")
                st.write(f"   💡 *{insight['recommendation']}*")
        else:
            st.success("All agents performing within normal parameters")
            
    def _render_cost_by_agent(self):
        """Render cost breakdown by agent."""
        cost_summary = self.cost_tracker.get_cost_summary(group_by="agent")
        breakdown = cost_summary.get("breakdown", {})
        
        if breakdown:
            agents = list(breakdown.keys())
            costs = [breakdown[agent]["cost"] for agent in agents]
            
            fig = px.bar(
                x=agents,
                y=costs,
                title="Cost by Agent",
                labels={"x": "Agent", "y": "Cost ($)"}
            )
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No cost data available")
            
    def _render_cost_by_model(self):
        """Render cost breakdown by model."""
        cost_summary = self.cost_tracker.get_cost_summary(group_by="model")
        breakdown = cost_summary.get("breakdown", {})
        
        if breakdown:
            models = list(breakdown.keys())
            costs = [breakdown[model]["cost"] for model in models]
            
            fig = px.pie(
                values=costs,
                names=models,
                title="Cost by Model"
            )
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No model cost data available")
            
    def _render_cost_recommendations(self):
        """Render cost optimization recommendations."""
        recommendations = self.cost_tracker.get_cost_optimization_recommendations()
        
        if recommendations:
            for rec in recommendations[:3]:  # Show top 3
                severity_icon = {
                    "high": "🔴",
                    "medium": "🟡", 
                    "low": "🟢"
                }.get(rec["severity"], "ℹ️")
                
                potential_savings = rec.get("potential_savings", 0)
                
                st.write(f"{severity_icon} **{rec['message']}**")
                st.write(f"   💰 Potential savings: ${potential_savings:.2f}")
                st.write(f"   💡 {rec['recommendation']}")
                st.write("---")
        else:
            st.success("No cost optimization recommendations at this time")
            
    def _render_model_comparison(self):
        """Render model cost comparison table."""
        model_comparison = self.cost_tracker.get_model_comparison()
        
        if model_comparison:
            table_data = []
            
            for model, stats in model_comparison.items():
                table_data.append({
                    "Model": model,
                    "Total Cost": f"${stats['total_cost']:.2f}",
                    "Requests": stats['total_requests'],
                    "Cost/Request": f"${stats['avg_cost_per_request']:.4f}",
                    "Cost/Token": f"${stats['avg_cost_per_token']:.6f}",
                    "Success Rate": f"{stats['success_rate']:.1%}"
                })
                
            df = pd.DataFrame(table_data)
            st.dataframe(df, use_container_width=True)
        else:
            st.info("No model comparison data available")
            
    def _render_quality_trends(self):
        """Render quality trends chart."""
        # Mock quality trend data
        import random
        now = datetime.now()
        times = [now - timedelta(hours=i) for i in range(24, 0, -1)]
        
        quality_scores = [random.uniform(7.5, 9.5) for _ in times]
        accuracy_scores = [random.uniform(80, 95) for _ in times]
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Scatter(x=times, y=quality_scores, name="Quality Score", line=dict(color="blue")),
            secondary_y=False,
        )
        
        fig.add_trace(
            go.Scatter(x=times, y=accuracy_scores, name="Accuracy %", line=dict(color="red")),
            secondary_y=True,
        )
        
        fig.update_xaxes(title_text="Time")
        fig.update_yaxes(title_text="Quality Score (0-10)", secondary_y=False)
        fig.update_yaxes(title_text="Accuracy (%)", secondary_y=True)
        
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main function to run the dashboard."""
    app = DashboardApp()
    app.run()


if __name__ == "__main__":
    main()