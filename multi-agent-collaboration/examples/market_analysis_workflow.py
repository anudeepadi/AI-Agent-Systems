"""
Market Analysis Workflow - Demonstrates multi-agent collaboration for market analysis.

This example shows how multiple specialized agents work together to perform
comprehensive market analysis including research, data analysis, trading signals,
and validation.
"""

import asyncio
import logging
import json
from typing import Dict, Any, List
from datetime import datetime

from ..orchestrator import AgentOrchestrator, Workflow, WorkflowResult, WorkflowStatus
from ..agents.research_agent import ResearchAgent
from ..agents.analysis_agent import AnalysisAgent
from ..agents.trading_agent import TradingAgent
from ..agents.validator_agent import ValidatorAgent

logger = logging.getLogger(__name__)


class MarketAnalysisWorkflow(Workflow):
    """
    Comprehensive market analysis workflow involving multiple agents.
    
    Workflow Steps:
    1. Research Agent: Gather market data and news
    2. Analysis Agent: Perform technical and statistical analysis
    3. Trading Agent: Generate trading signals
    4. Validator Agent: Validate all results
    5. Consensus: Achieve consensus on final recommendation
    """
    
    def __init__(self):
        """Initialize the market analysis workflow."""
        super().__init__(name="market_analysis", timeout=120.0)
        
    async def execute(
        self,
        workflow_id: str,
        data: Dict[str, Any],
        orchestrator: AgentOrchestrator
    ) -> WorkflowResult:
        """
        Execute the market analysis workflow.
        
        Args:
            workflow_id: Unique workflow execution ID
            data: Input data containing symbol and analysis parameters
            orchestrator: Orchestrator instance
            
        Returns:
            WorkflowResult with comprehensive market analysis
        """
        start_time = datetime.utcnow().timestamp()
        results = {}
        errors = []
        metrics = {
            "agents_involved": 4,
            "workflow_steps": 5,
            "consensus_required": True
        }
        
        try:
            # Extract input parameters
            symbol = data.get("symbol", "AAPL")
            timeframe = data.get("timeframe", "1d")
            analysis_depth = data.get("analysis_depth", "comprehensive")
            
            logger.info(f"Starting market analysis workflow for {symbol}")
            
            # Step 1: Research Phase
            logger.info("Step 1: Gathering market research")
            research_result = await self._conduct_research(
                orchestrator, symbol, timeframe, workflow_id
            )
            results["research"] = research_result
            
            if not research_result.get("success", False):
                errors.append("Research phase failed")
                
            # Step 2: Analysis Phase
            logger.info("Step 2: Performing technical analysis")
            analysis_result = await self._perform_analysis(
                orchestrator, symbol, research_result, workflow_id
            )
            results["analysis"] = analysis_result
            
            if not analysis_result.get("success", False):
                errors.append("Analysis phase failed")
                
            # Step 3: Trading Signal Generation
            logger.info("Step 3: Generating trading signals")
            trading_result = await self._generate_trading_signals(
                orchestrator, symbol, research_result, analysis_result, workflow_id
            )
            results["trading"] = trading_result
            
            if not trading_result.get("success", False):
                errors.append("Trading signal generation failed")
                
            # Step 4: Validation Phase
            logger.info("Step 4: Validating all results")
            validation_result = await self._validate_results(
                orchestrator, results, workflow_id
            )
            results["validation"] = validation_result
            
            if not validation_result.get("success", False):
                errors.append("Validation phase failed")
                
            # Step 5: Consensus Phase
            logger.info("Step 5: Achieving consensus")
            consensus_result = await self._achieve_consensus(
                orchestrator, results, workflow_id
            )
            results["consensus"] = consensus_result
            
            if not consensus_result.get("success", False):
                errors.append("Consensus phase failed")
                
            # Compile final recommendation
            final_recommendation = self._compile_final_recommendation(results)
            results["final_recommendation"] = final_recommendation
            
            # Calculate metrics
            end_time = datetime.utcnow().timestamp()
            metrics.update({
                "execution_time": end_time - start_time,
                "success_rate": (5 - len(errors)) / 5,
                "data_quality_score": validation_result.get("data_quality_score", 0.0),
                "consensus_confidence": consensus_result.get("confidence", 0.0)
            })
            
            # Determine overall status
            if len(errors) == 0:
                status = WorkflowStatus.COMPLETED
            elif len(errors) < 3:  # Allow some failures
                status = WorkflowStatus.COMPLETED
            else:
                status = WorkflowStatus.FAILED
                
            logger.info(f"Market analysis workflow completed with status: {status}")
            
            return WorkflowResult(
                workflow_id=workflow_id,
                status=status,
                start_time=start_time,
                end_time=end_time,
                results=results,
                errors=errors,
                metrics=metrics
            )
            
        except Exception as e:
            logger.error(f"Market analysis workflow failed: {e}")
            end_time = datetime.utcnow().timestamp()
            
            return WorkflowResult(
                workflow_id=workflow_id,
                status=WorkflowStatus.FAILED,
                start_time=start_time,
                end_time=end_time,
                results=results,
                errors=errors + [str(e)],
                metrics=metrics
            )
            
    async def _conduct_research(
        self,
        orchestrator: AgentOrchestrator,
        symbol: str,
        timeframe: str,
        workflow_id: str
    ) -> Dict[str, Any]:
        """Conduct market research using Research Agent."""
        try:
            # Send research request to Research Agent
            research_message = await orchestrator.send_message(
                message_type="research_request",
                sender="workflow_orchestrator",
                recipient="research_agent",
                payload={
                    "query": f"{symbol} market analysis {timeframe}",
                    "sources": ["web", "news", "academic"],
                    "max_results": 20,
                    "include_sentiment": True,
                    "include_technical": True
                },
                correlation_id=workflow_id,
                wait_response=True
            )
            
            if research_message and "result" in research_message.payload:
                research_data = research_message.payload["result"]
                
                return {
                    "success": True,
                    "data": research_data,
                    "sources_analyzed": len(research_data.get("sources", {})),
                    "confidence": research_data.get("confidence", 0.0),
                    "sentiment": research_data.get("sentiment", "neutral"),
                    "key_insights": research_data.get("summary", "")
                }
            else:
                return {
                    "success": False,
                    "error": "No response from research agent",
                    "data": {}
                }
                
        except Exception as e:
            logger.error(f"Research phase failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "data": {}
            }
            
    async def _perform_analysis(
        self,
        orchestrator: AgentOrchestrator,
        symbol: str,
        research_result: Dict[str, Any],
        workflow_id: str
    ) -> Dict[str, Any]:
        """Perform technical analysis using Analysis Agent."""
        try:
            # Generate mock market data for analysis
            mock_market_data = self._generate_mock_market_data(symbol)
            
            # Send analysis request to Analysis Agent
            analysis_message = await orchestrator.send_message(
                message_type="analyze_data",
                sender="workflow_orchestrator",
                recipient="analysis_agent",
                payload={
                    "data": mock_market_data,
                    "types": ["statistical", "pattern", "time_series"],
                    "symbol": symbol,
                    "research_context": research_result.get("data", {})
                },
                correlation_id=workflow_id,
                wait_response=True
            )
            
            if analysis_message and "result" in analysis_message.payload:
                analysis_data = analysis_message.payload["result"]
                
                return {
                    "success": True,
                    "data": analysis_data,
                    "data_points": analysis_data.get("data_points", 0),
                    "insights": analysis_data.get("insights", []),
                    "recommendations": analysis_data.get("recommendations", []),
                    "quality_score": analysis_data.get("quality_score", 0.0)
                }
            else:
                return {
                    "success": False,
                    "error": "No response from analysis agent",
                    "data": {}
                }
                
        except Exception as e:
            logger.error(f"Analysis phase failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "data": {}
            }
            
    async def _generate_trading_signals(
        self,
        orchestrator: AgentOrchestrator,
        symbol: str,
        research_result: Dict[str, Any],
        analysis_result: Dict[str, Any],
        workflow_id: str
    ) -> Dict[str, Any]:
        """Generate trading signals using Trading Agent."""
        try:
            # Prepare market data and indicators from analysis
            market_data = {
                "symbol": symbol,
                "price": 150.0,  # Mock current price
                "volume": 1000000,
                "volatility": 0.25
            }
            
            indicators = {
                "rsi": 65,
                "macd": {"signal": 0.5, "histogram": 0.2},
                "sma_20": 148.0,
                "bollinger_bands": {"upper": 155, "lower": 145}
            }
            
            # Send signal generation request to Trading Agent
            trading_message = await orchestrator.send_message(
                message_type="generate_signal",
                sender="workflow_orchestrator",
                recipient="trading_agent",
                payload={
                    "symbol": symbol,
                    "market_data": market_data,
                    "indicators": indicators,
                    "strategy": "momentum",
                    "research_context": research_result.get("data", {}),
                    "analysis_context": analysis_result.get("data", {})
                },
                correlation_id=workflow_id,
                wait_response=True
            )
            
            if trading_message and "result" in trading_message.payload:
                trading_data = trading_message.payload["result"]
                
                return {
                    "success": True,
                    "data": trading_data,
                    "signal": trading_data.get("signal", {}),
                    "risk_metrics": trading_data.get("risk_metrics", {}),
                    "execution_ready": trading_data.get("execution_ready", False)
                }
            else:
                return {
                    "success": False,
                    "error": "No response from trading agent",
                    "data": {}
                }
                
        except Exception as e:
            logger.error(f"Trading signal generation failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "data": {}
            }
            
    async def _validate_results(
        self,
        orchestrator: AgentOrchestrator,
        results: Dict[str, Any],
        workflow_id: str
    ) -> Dict[str, Any]:
        """Validate all results using Validator Agent."""
        try:
            # Prepare validation data
            validation_data = {
                "research_results": results.get("research", {}),
                "analysis_results": results.get("analysis", {}),
                "trading_results": results.get("trading", {}),
                "workflow_id": workflow_id,
                "timestamp": datetime.utcnow().isoformat()
            }
            
            # Send validation request to Validator Agent
            validation_message = await orchestrator.send_message(
                message_type="quality_check",
                sender="workflow_orchestrator",
                recipient="validator_agent",
                payload={
                    "data": validation_data,
                    "metrics": ["completeness", "accuracy", "consistency", "timeliness"],
                    "strict_mode": False
                },
                correlation_id=workflow_id,
                wait_response=True
            )
            
            if validation_message and "result" in validation_message.payload:
                validation_data = validation_message.payload["result"]
                
                return {
                    "success": True,
                    "data": validation_data,
                    "overall_quality": validation_data.get("overall_quality", "medium"),
                    "quality_score": validation_data.get("quality_score", 0.0),
                    "issues": validation_data.get("issues", []),
                    "improvements": validation_data.get("improvements", [])
                }
            else:
                return {
                    "success": False,
                    "error": "No response from validator agent",
                    "data": {}
                }
                
        except Exception as e:
            logger.error(f"Validation phase failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "data": {}
            }
            
    async def _achieve_consensus(
        self,
        orchestrator: AgentOrchestrator,
        results: Dict[str, Any],
        workflow_id: str
    ) -> Dict[str, Any]:
        """Achieve consensus among all agents."""
        try:
            # Prepare consensus query
            consensus_query = {
                "type": "market_recommendation",
                "data": {
                    "symbol": results.get("research", {}).get("data", {}).get("symbol", "UNKNOWN"),
                    "research_confidence": results.get("research", {}).get("confidence", 0.0),
                    "analysis_quality": results.get("analysis", {}).get("quality_score", 0.0),
                    "trading_signal": results.get("trading", {}).get("signal", {}),
                    "validation_score": results.get("validation", {}).get("quality_score", 0.0)
                }
            }
            
            # Get consensus from all agents
            agent_ids = ["research_agent", "analysis_agent", "trading_agent", "validator_agent"]
            consensus_result = await orchestrator.get_consensus(
                agent_ids=agent_ids,
                query=consensus_query,
                consensus_type="weighted",
                timeout=30.0
            )
            
            return {
                "success": True,
                "data": consensus_result,
                "consensus": consensus_result.get("consensus"),
                "confidence": consensus_result.get("confidence", 0.0),
                "votes": consensus_result.get("votes", {}),
                "unanimous": consensus_result.get("unanimous", False)
            }
            
        except Exception as e:
            logger.error(f"Consensus phase failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "data": {}
            }
            
    def _compile_final_recommendation(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Compile final market analysis recommendation."""
        # Extract key information from each phase
        research = results.get("research", {})
        analysis = results.get("analysis", {})
        trading = results.get("trading", {})
        validation = results.get("validation", {})
        consensus = results.get("consensus", {})
        
        # Calculate overall confidence
        confidence_scores = [
            research.get("confidence", 0.0),
            analysis.get("quality_score", 0.0),
            validation.get("quality_score", 0.0),
            consensus.get("confidence", 0.0)
        ]
        overall_confidence = sum(confidence_scores) / len(confidence_scores)
        
        # Determine recommendation
        trading_signal = trading.get("signal", {})
        consensus_decision = consensus.get("consensus", "neutral")
        
        if consensus_decision == "approve" and overall_confidence > 0.7:
            recommendation = "BUY"
        elif consensus_decision == "reject" or overall_confidence < 0.3:
            recommendation = "SELL"
        else:
            recommendation = "HOLD"
            
        return {
            "recommendation": recommendation,
            "confidence": overall_confidence,
            "trading_signal": trading_signal,
            "consensus_decision": consensus_decision,
            "key_insights": [
                f"Research confidence: {research.get('confidence', 0.0):.1%}",
                f"Analysis quality: {analysis.get('quality_score', 0.0):.1%}",
                f"Validation score: {validation.get('quality_score', 0.0):.1%}",
                f"Agent consensus: {consensus_decision}"
            ],
            "risk_assessment": trading.get("risk_metrics", {}),
            "execution_parameters": {
                "entry_price": trading_signal.get("entry_price", 0),
                "stop_loss": trading_signal.get("stop_loss", 0),
                "take_profit": trading_signal.get("take_profit", 0),
                "position_size": trading_signal.get("position_size", 0)
            },
            "quality_metrics": {
                "overall_quality": validation.get("overall_quality", "medium"),
                "data_completeness": 1.0,  # All phases completed
                "consensus_strength": consensus.get("confidence", 0.0)
            },
            "timestamp": datetime.utcnow().isoformat(),
            "workflow_summary": {
                "phases_completed": len([r for r in results.values() if r.get("success", False)]),
                "total_phases": 5,
                "execution_time": results.get("execution_time", 0),
                "agents_involved": 4
            }
        }
        
    def _generate_mock_market_data(self, symbol: str) -> List[float]:
        """Generate mock market data for analysis."""
        # Generate realistic price movements
        import random
        
        base_price = 150.0
        prices = [base_price]
        
        for i in range(100):
            # Random walk with slight upward bias
            change = random.gauss(0.001, 0.02)  # 0.1% daily return, 2% volatility
            new_price = prices[-1] * (1 + change)
            prices.append(new_price)
            
        return prices[1:]  # Remove initial price


async def run_market_analysis_example():
    """
    Run the market analysis workflow example.
    
    This demonstrates the complete multi-agent collaboration process.
    """
    logger.info("Starting Market Analysis Workflow Example")
    
    # Initialize orchestrator
    orchestrator = AgentOrchestrator()
    await orchestrator.initialize()
    
    try:
        # Register agents
        research_agent = ResearchAgent()
        analysis_agent = AnalysisAgent()
        trading_agent = TradingAgent()
        validator_agent = ValidatorAgent()
        
        orchestrator.register_agent("research_agent", research_agent)
        orchestrator.register_agent("analysis_agent", analysis_agent)
        orchestrator.register_agent("trading_agent", trading_agent)
        orchestrator.register_agent("validator_agent", validator_agent)
        
        # Register workflow
        market_workflow = MarketAnalysisWorkflow()
        orchestrator.register_workflow("market_analysis", market_workflow)
        
        # Execute workflow
        result = await orchestrator.execute_workflow(
            workflow_name="market_analysis",
            data={
                "symbol": "AAPL",
                "timeframe": "1d",
                "analysis_depth": "comprehensive"
            },
            timeout=180.0
        )
        
        # Display results
        print("\n" + "="*60)
        print("MARKET ANALYSIS WORKFLOW RESULTS")
        print("="*60)
        
        print(f"Status: {result.status.value}")
        print(f"Execution Time: {result.metrics.get('execution_time', 0):.2f} seconds")
        print(f"Success Rate: {result.metrics.get('success_rate', 0):.1%}")
        
        if result.results.get("final_recommendation"):
            rec = result.results["final_recommendation"]
            print(f"\nFINAL RECOMMENDATION: {rec['recommendation']}")
            print(f"Confidence: {rec['confidence']:.1%}")
            print(f"Consensus: {rec['consensus_decision']}")
            
            print("\nKey Insights:")
            for insight in rec.get("key_insights", []):
                print(f"  • {insight}")
                
            if rec.get("execution_parameters"):
                params = rec["execution_parameters"]
                print(f"\nExecution Parameters:")
                print(f"  Entry Price: ${params.get('entry_price', 0):.2f}")
                print(f"  Stop Loss: ${params.get('stop_loss', 0):.2f}")
                print(f"  Take Profit: ${params.get('take_profit', 0):.2f}")
                print(f"  Position Size: {params.get('position_size', 0):.1%}")
                
        if result.errors:
            print(f"\nErrors ({len(result.errors)}):")
            for error in result.errors:
                print(f"  • {error}")
                
        print("\n" + "="*60)
        
        # Get orchestrator metrics
        metrics = await orchestrator.get_metrics()
        print(f"Active Workflows: {metrics['active_workflows']}")
        print(f"Registered Agents: {metrics['registered_agents']}")
        
        for agent_id, agent_metrics in metrics.get("agent_metrics", {}).items():
            print(f"{agent_id}: {agent_metrics.get('messages_processed', 0)} messages processed")
            
    finally:
        await orchestrator.shutdown()


if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run the example
    asyncio.run(run_market_analysis_example())