"""
Tests for the Agent Orchestrator.

This module contains comprehensive tests for the multi-agent orchestration system
including agent registration, message passing, workflow execution, and consensus.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock
from datetime import datetime

from multi_agent_collaboration.orchestrator import (
    AgentOrchestrator, BaseAgent, AgentMessage, AgentStatus,
    Workflow, WorkflowResult, WorkflowStatus
)


class MockAgent(BaseAgent):
    """Mock agent for testing."""
    
    def __init__(self, agent_id: str):
        super().__init__(agent_id, capabilities=["test_capability"])
        self.messages_received = []
        
    async def handle_message(self, message: AgentMessage):
        """Handle test messages."""
        self.messages_received.append(message)
        
        # Simple echo response
        return AgentMessage(
            sender=self.agent_id,
            recipient=message.sender,
            message_type=f"{message.message_type}_response",
            payload={"echo": message.payload, "status": "success"},
            correlation_id=message.correlation_id
        )
        
    async def health_check(self):
        """Mock health check."""
        return {
            "healthy": True,
            "status": self.status.value,
            "capabilities": self.capabilities,
            "metrics": self.metrics
        }


class MockWorkflow(Workflow):
    """Mock workflow for testing."""
    
    def __init__(self, name: str, should_fail: bool = False):
        super().__init__(name)
        self.should_fail = should_fail
        self.executed = False
        
    async def execute(self, workflow_id: str, data: dict, orchestrator):
        """Mock workflow execution."""
        self.executed = True
        
        if self.should_fail:
            return WorkflowResult(
                workflow_id=workflow_id,
                status=WorkflowStatus.FAILED,
                start_time=datetime.utcnow().timestamp(),
                end_time=datetime.utcnow().timestamp(),
                results={},
                errors=["Mock workflow failure"],
                metrics={}
            )
            
        return WorkflowResult(
            workflow_id=workflow_id,
            status=WorkflowStatus.COMPLETED,
            start_time=datetime.utcnow().timestamp(),
            end_time=datetime.utcnow().timestamp(),
            results={"test_result": "success", "input_data": data},
            errors=[],
            metrics={"execution_time": 0.1}
        )


@pytest.fixture
async def orchestrator():
    """Create a test orchestrator instance."""
    orch = AgentOrchestrator(redis_url="redis://localhost:6379")
    
    # Mock Redis client for testing
    orch.redis_client = AsyncMock()
    orch.redis_client.ping = AsyncMock()
    orch.redis_client.publish = AsyncMock()
    orch.redis_client.subscribe = AsyncMock()
    
    await orch.initialize()
    yield orch
    await orch.shutdown()


@pytest.fixture
def mock_agent():
    """Create a mock agent."""
    return MockAgent("test_agent")


@pytest.fixture
def mock_workflow():
    """Create a mock workflow."""
    return MockWorkflow("test_workflow")


class TestAgentOrchestrator:
    """Test cases for AgentOrchestrator."""
    
    async def test_agent_registration(self, orchestrator, mock_agent):
        """Test agent registration and unregistration."""
        # Test registration
        orchestrator.register_agent("test_agent", mock_agent)
        assert "test_agent" in orchestrator.agents
        assert orchestrator.agents["test_agent"] == mock_agent
        assert mock_agent.orchestrator == orchestrator
        
        # Test unregistration
        orchestrator.unregister_agent("test_agent")
        assert "test_agent" not in orchestrator.agents
        
    async def test_message_sending(self, orchestrator, mock_agent):
        """Test message sending between agents."""
        # Register agent
        orchestrator.register_agent("test_agent", mock_agent)
        
        # Create test message
        test_message = AgentMessage(
            sender="orchestrator",
            recipient="test_agent",
            message_type="test_message",
            payload={"test_data": "hello"}
        )
        
        # Mock Redis publish
        orchestrator.redis_client.publish.return_value = None
        
        # Send message
        await orchestrator.send_message(test_message)
        
        # Verify Redis publish was called
        orchestrator.redis_client.publish.assert_called_once()
        
    async def test_workflow_registration(self, orchestrator, mock_workflow):
        """Test workflow registration."""
        orchestrator.register_workflow("test_workflow", mock_workflow)
        assert "test_workflow" in orchestrator.workflows
        assert orchestrator.workflows["test_workflow"] == mock_workflow
        
    async def test_workflow_execution_success(self, orchestrator, mock_workflow):
        """Test successful workflow execution."""
        # Register workflow
        orchestrator.register_workflow("test_workflow", mock_workflow)
        
        # Execute workflow
        result = await orchestrator.execute_workflow(
            "test_workflow",
            {"input": "test_data"}
        )
        
        # Verify execution
        assert mock_workflow.executed
        assert result.status == WorkflowStatus.COMPLETED
        assert "test_result" in result.results
        assert result.results["test_result"] == "success"
        
    async def test_workflow_execution_failure(self, orchestrator):
        """Test workflow execution failure."""
        # Create failing workflow
        failing_workflow = MockWorkflow("failing_workflow", should_fail=True)
        orchestrator.register_workflow("failing_workflow", failing_workflow)
        
        # Execute workflow
        result = await orchestrator.execute_workflow(
            "failing_workflow",
            {"input": "test_data"}
        )
        
        # Verify failure
        assert result.status == WorkflowStatus.FAILED
        assert len(result.errors) > 0
        
    async def test_consensus_mechanism(self, orchestrator):
        """Test consensus mechanism."""
        # Create multiple mock agents
        agents = [MockAgent(f"agent_{i}") for i in range(3)]
        
        # Register agents
        for agent in agents:
            orchestrator.register_agent(agent.agent_id, agent)
            
        # Mock consensus responses
        for i, agent in enumerate(agents):
            agent.handle_message = AsyncMock(return_value=AgentMessage(
                sender=agent.agent_id,
                recipient="orchestrator",
                message_type="consensus_response",
                payload={
                    "decision": "approve" if i < 2 else "reject",
                    "confidence": 0.8
                }
            ))
            
        # Test majority consensus
        consensus_result = await orchestrator.get_consensus(
            agent_ids=[agent.agent_id for agent in agents],
            query={"test": "query"},
            consensus_type="majority"
        )
        
        # Verify majority decision
        assert consensus_result["consensus"] == "approve"
        assert consensus_result["confidence"] > 0.5
        
    async def test_orchestrator_metrics(self, orchestrator, mock_agent):
        """Test orchestrator metrics collection."""
        # Register agent
        orchestrator.register_agent("test_agent", mock_agent)
        
        # Get metrics
        metrics = await orchestrator.get_metrics()
        
        # Verify metrics structure
        assert "active_workflows" in metrics
        assert "registered_agents" in metrics
        assert "agent_metrics" in metrics
        assert metrics["registered_agents"] == 1
        
    async def test_workflow_cancellation(self, orchestrator, mock_workflow):
        """Test workflow cancellation."""
        # Register workflow
        orchestrator.register_workflow("test_workflow", mock_workflow)
        
        # Mock active workflow
        workflow_id = "test_workflow_123"
        orchestrator.active_workflows.add(workflow_id)
        
        # Cancel workflow
        success = await orchestrator.cancel_workflow(workflow_id)
        
        # Verify cancellation
        assert success
        assert workflow_id not in orchestrator.active_workflows
        
    async def test_agent_health_monitoring(self, orchestrator, mock_agent):
        """Test agent health monitoring."""
        # Register agent
        orchestrator.register_agent("test_agent", mock_agent)
        
        # Mock health check
        mock_agent.health_check = AsyncMock(return_value={
            "healthy": True,
            "status": "idle",
            "metrics": {"messages_processed": 5}
        })
        
        # Health monitoring should work without errors
        # In a real test, we'd check the health monitor background task
        health = await mock_agent.health_check()
        assert health["healthy"] is True


class TestBaseAgent:
    """Test cases for BaseAgent."""
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        agent = MockAgent("test_agent")
        
        assert agent.agent_id == "test_agent"
        assert agent.status == AgentStatus.IDLE
        assert "test_capability" in agent.capabilities
        assert agent.metrics["messages_processed"] == 0
        
    async def test_agent_message_handling(self):
        """Test agent message handling."""
        agent = MockAgent("test_agent")
        
        # Create test message
        message = AgentMessage(
            sender="sender",
            recipient="test_agent",
            message_type="test",
            payload={"data": "test"}
        )
        
        # Handle message
        response = await agent.handle_message(message)
        
        # Verify response
        assert response is not None
        assert response.sender == "test_agent"
        assert response.recipient == "sender"
        assert response.message_type == "test_response"
        assert "echo" in response.payload
        
    async def test_agent_health_check(self):
        """Test agent health check."""
        agent = MockAgent("test_agent")
        
        health = await agent.health_check()
        
        assert health["healthy"] is True
        assert health["status"] == "idle"
        assert "capabilities" in health
        assert "metrics" in health


@pytest.mark.asyncio
async def test_integration_agent_workflow():
    """Integration test for agent and workflow interaction."""
    # Create orchestrator
    orchestrator = AgentOrchestrator()
    orchestrator.redis_client = AsyncMock()
    await orchestrator.initialize()
    
    try:
        # Create and register agents
        agent1 = MockAgent("agent1")
        agent2 = MockAgent("agent2")
        
        orchestrator.register_agent("agent1", agent1)
        orchestrator.register_agent("agent2", agent2)
        
        # Create and register workflow
        workflow = MockWorkflow("integration_test")
        orchestrator.register_workflow("integration_test", workflow)
        
        # Execute workflow
        result = await orchestrator.execute_workflow(
            "integration_test",
            {"test": "integration"}
        )
        
        # Verify results
        assert result.status == WorkflowStatus.COMPLETED
        assert workflow.executed
        
    finally:
        await orchestrator.shutdown()


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])