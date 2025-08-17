"""
Agent Orchestrator - Manages lifecycle and coordination of multiple AI agents.

This module provides the core orchestration functionality for managing multiple
specialized agents, handling inter-agent communication, consensus mechanisms,
and workflow execution.
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Callable
from datetime import datetime
import redis.asyncio as redis
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)


class AgentStatus(Enum):
    """Agent operational status."""
    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"
    OFFLINE = "offline"


class WorkflowStatus(Enum):
    """Workflow execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class AgentMessage:
    """Message structure for inter-agent communication."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender: str = ""
    recipient: str = ""
    message_type: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    correlation_id: Optional[str] = None
    requires_response: bool = False
    priority: int = 0


@dataclass
class WorkflowResult:
    """Result of a workflow execution."""
    workflow_id: str
    status: WorkflowStatus
    start_time: float
    end_time: float
    results: Dict[str, Any]
    errors: List[str]
    metrics: Dict[str, Any]


class AgentOrchestrator:
    """
    Central orchestrator for managing multiple AI agents.
    
    Handles agent lifecycle, message routing, workflow execution,
    and consensus mechanisms for multi-agent systems.
    """
    
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        max_concurrent_workflows: int = 10,
        message_timeout: float = 30.0,
        enable_consensus: bool = True
    ):
        """
        Initialize the orchestrator.
        
        Args:
            redis_url: Redis connection URL for message broker
            max_concurrent_workflows: Maximum concurrent workflow executions
            message_timeout: Timeout for agent responses in seconds
            enable_consensus: Enable consensus mechanisms for decisions
        """
        self.redis_url = redis_url
        self.redis_client: Optional[redis.Redis] = None
        self.agents: Dict[str, 'BaseAgent'] = {}
        self.workflows: Dict[str, 'Workflow'] = {}
        self.active_workflows: Set[str] = set()
        self.max_concurrent_workflows = max_concurrent_workflows
        self.message_timeout = message_timeout
        self.enable_consensus = enable_consensus
        self._running = False
        self._message_handlers: Dict[str, List[Callable]] = {}
        self._workflow_semaphore = asyncio.Semaphore(max_concurrent_workflows)
        
    async def initialize(self) -> None:
        """Initialize orchestrator and establish connections."""
        logger.info("Initializing Agent Orchestrator")
        self.redis_client = await redis.from_url(
            self.redis_url,
            encoding="utf-8",
            decode_responses=True
        )
        self._running = True
        
        # Start background tasks
        asyncio.create_task(self._message_router())
        asyncio.create_task(self._health_monitor())
        
    async def shutdown(self) -> None:
        """Gracefully shutdown orchestrator."""
        logger.info("Shutting down Agent Orchestrator")
        self._running = False
        
        # Cancel active workflows
        for workflow_id in list(self.active_workflows):
            await self.cancel_workflow(workflow_id)
            
        # Close Redis connection
        if self.redis_client:
            await self.redis_client.close()
            
    def register_agent(self, agent_id: str, agent: 'BaseAgent') -> None:
        """
        Register an agent with the orchestrator.
        
        Args:
            agent_id: Unique identifier for the agent
            agent: Agent instance
        """
        if agent_id in self.agents:
            raise ValueError(f"Agent {agent_id} already registered")
            
        self.agents[agent_id] = agent
        agent.orchestrator = self
        logger.info(f"Registered agent: {agent_id}")
        
    def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent from the orchestrator."""
        if agent_id in self.agents:
            del self.agents[agent_id]
            logger.info(f"Unregistered agent: {agent_id}")
            
    async def send_message(
        self,
        message: AgentMessage,
        wait_response: bool = False
    ) -> Optional[AgentMessage]:
        """
        Send message to an agent.
        
        Args:
            message: Message to send
            wait_response: Whether to wait for a response
            
        Returns:
            Response message if wait_response is True
        """
        if not self.redis_client:
            raise RuntimeError("Orchestrator not initialized")
            
        # Publish message to Redis channel
        channel = f"agent:{message.recipient}"
        await self.redis_client.publish(
            channel,
            json.dumps({
                "id": message.id,
                "sender": message.sender,
                "recipient": message.recipient,
                "message_type": message.message_type,
                "payload": message.payload,
                "timestamp": message.timestamp,
                "correlation_id": message.correlation_id,
                "requires_response": message.requires_response,
                "priority": message.priority
            })
        )
        
        if wait_response:
            return await self._wait_for_response(message.id)
            
        return None
        
    async def broadcast_message(
        self,
        message: AgentMessage,
        agent_ids: Optional[List[str]] = None
    ) -> None:
        """
        Broadcast message to multiple agents.
        
        Args:
            message: Message to broadcast
            agent_ids: List of agent IDs (None for all agents)
        """
        targets = agent_ids or list(self.agents.keys())
        
        tasks = []
        for agent_id in targets:
            msg = AgentMessage(
                sender=message.sender,
                recipient=agent_id,
                message_type=message.message_type,
                payload=message.payload,
                correlation_id=message.correlation_id,
                priority=message.priority
            )
            tasks.append(self.send_message(msg))
            
        await asyncio.gather(*tasks)
        
    async def execute_workflow(
        self,
        workflow_name: str,
        data: Dict[str, Any],
        timeout: Optional[float] = None
    ) -> WorkflowResult:
        """
        Execute a predefined workflow.
        
        Args:
            workflow_name: Name of the workflow to execute
            data: Input data for the workflow
            timeout: Workflow execution timeout
            
        Returns:
            WorkflowResult with execution details
        """
        if workflow_name not in self.workflows:
            raise ValueError(f"Unknown workflow: {workflow_name}")
            
        workflow_id = str(uuid.uuid4())
        workflow = self.workflows[workflow_name]
        
        async with self._workflow_semaphore:
            self.active_workflows.add(workflow_id)
            
            try:
                result = await asyncio.wait_for(
                    workflow.execute(workflow_id, data, self),
                    timeout=timeout or workflow.timeout
                )
                return result
                
            except asyncio.TimeoutError:
                logger.error(f"Workflow {workflow_id} timed out")
                return WorkflowResult(
                    workflow_id=workflow_id,
                    status=WorkflowStatus.FAILED,
                    start_time=time.time(),
                    end_time=time.time(),
                    results={},
                    errors=[f"Workflow timed out after {timeout}s"],
                    metrics={}
                )
                
            finally:
                self.active_workflows.discard(workflow_id)
                
    async def get_consensus(
        self,
        agent_ids: List[str],
        query: Dict[str, Any],
        consensus_type: str = "majority",
        timeout: float = 10.0
    ) -> Dict[str, Any]:
        """
        Get consensus from multiple agents.
        
        Args:
            agent_ids: List of agents to query
            query: Query data
            consensus_type: Type of consensus (majority, weighted, unanimous)
            timeout: Timeout for gathering responses
            
        Returns:
            Consensus result
        """
        if not self.enable_consensus:
            raise RuntimeError("Consensus mechanisms disabled")
            
        # Send query to all agents
        correlation_id = str(uuid.uuid4())
        responses = []
        
        for agent_id in agent_ids:
            message = AgentMessage(
                sender="orchestrator",
                recipient=agent_id,
                message_type="consensus_query",
                payload=query,
                correlation_id=correlation_id,
                requires_response=True
            )
            response = await self.send_message(message, wait_response=True)
            if response:
                responses.append(response)
                
        # Process consensus based on type
        if consensus_type == "majority":
            return self._calculate_majority_consensus(responses)
        elif consensus_type == "weighted":
            return self._calculate_weighted_consensus(responses)
        elif consensus_type == "unanimous":
            return self._calculate_unanimous_consensus(responses)
        else:
            raise ValueError(f"Unknown consensus type: {consensus_type}")
            
    def _calculate_majority_consensus(
        self,
        responses: List[AgentMessage]
    ) -> Dict[str, Any]:
        """Calculate majority consensus from agent responses."""
        if not responses:
            return {"consensus": None, "confidence": 0.0}
            
        # Count votes
        votes = {}
        for response in responses:
            decision = response.payload.get("decision")
            if decision:
                votes[decision] = votes.get(decision, 0) + 1
                
        # Find majority
        total_votes = sum(votes.values())
        if total_votes == 0:
            return {"consensus": None, "confidence": 0.0}
            
        majority_decision = max(votes, key=votes.get)
        confidence = votes[majority_decision] / total_votes
        
        return {
            "consensus": majority_decision,
            "confidence": confidence,
            "votes": votes,
            "total_votes": total_votes
        }
        
    def _calculate_weighted_consensus(
        self,
        responses: List[AgentMessage]
    ) -> Dict[str, Any]:
        """Calculate weighted consensus based on agent confidence."""
        if not responses:
            return {"consensus": None, "confidence": 0.0}
            
        weighted_votes = {}
        total_weight = 0
        
        for response in responses:
            decision = response.payload.get("decision")
            confidence = response.payload.get("confidence", 1.0)
            
            if decision:
                weighted_votes[decision] = weighted_votes.get(decision, 0) + confidence
                total_weight += confidence
                
        if total_weight == 0:
            return {"consensus": None, "confidence": 0.0}
            
        consensus_decision = max(weighted_votes, key=weighted_votes.get)
        confidence = weighted_votes[consensus_decision] / total_weight
        
        return {
            "consensus": consensus_decision,
            "confidence": confidence,
            "weighted_votes": weighted_votes,
            "total_weight": total_weight
        }
        
    def _calculate_unanimous_consensus(
        self,
        responses: List[AgentMessage]
    ) -> Dict[str, Any]:
        """Check for unanimous consensus among agents."""
        if not responses:
            return {"consensus": None, "confidence": 0.0}
            
        decisions = set()
        for response in responses:
            decision = response.payload.get("decision")
            if decision:
                decisions.add(decision)
                
        if len(decisions) == 1:
            return {
                "consensus": list(decisions)[0],
                "confidence": 1.0,
                "unanimous": True
            }
        else:
            return {
                "consensus": None,
                "confidence": 0.0,
                "unanimous": False,
                "decisions": list(decisions)
            }
            
    async def _wait_for_response(
        self,
        message_id: str,
        timeout: Optional[float] = None
    ) -> Optional[AgentMessage]:
        """Wait for a response to a specific message."""
        timeout = timeout or self.message_timeout
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            # Check for response in Redis
            response_key = f"response:{message_id}"
            response_data = await self.redis_client.get(response_key)
            
            if response_data:
                await self.redis_client.delete(response_key)
                return AgentMessage(**json.loads(response_data))
                
            await asyncio.sleep(0.1)
            
        return None
        
    async def _message_router(self) -> None:
        """Background task to route messages between agents."""
        if not self.redis_client:
            return
            
        pubsub = self.redis_client.pubsub()
        
        # Subscribe to all agent channels
        for agent_id in self.agents:
            await pubsub.subscribe(f"agent:{agent_id}")
            
        while self._running:
            try:
                message = await pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=1.0
                )
                
                if message and message["type"] == "message":
                    await self._handle_message(message["data"])
                    
            except Exception as e:
                logger.error(f"Error in message router: {e}")
                
    async def _handle_message(self, message_data: str) -> None:
        """Handle incoming message."""
        try:
            data = json.loads(message_data)
            message = AgentMessage(**data)
            
            # Route to appropriate handler
            if message.recipient in self.agents:
                agent = self.agents[message.recipient]
                response = await agent.handle_message(message)
                
                if message.requires_response and response:
                    # Store response for waiting coroutines
                    response_key = f"response:{message.id}"
                    await self.redis_client.set(
                        response_key,
                        json.dumps({
                            "id": response.id,
                            "sender": response.sender,
                            "recipient": response.recipient,
                            "message_type": response.message_type,
                            "payload": response.payload,
                            "timestamp": response.timestamp,
                            "correlation_id": response.correlation_id,
                            "requires_response": response.requires_response,
                            "priority": response.priority
                        }),
                        ex=60  # Expire after 60 seconds
                    )
                    
        except Exception as e:
            logger.error(f"Error handling message: {e}")
            
    async def _health_monitor(self) -> None:
        """Monitor health of registered agents."""
        while self._running:
            for agent_id, agent in self.agents.items():
                try:
                    health = await agent.health_check()
                    
                    if not health["healthy"]:
                        logger.warning(f"Agent {agent_id} unhealthy: {health}")
                        
                        # Store health metrics
                        if self.redis_client:
                            await self.redis_client.hset(
                                f"agent:health:{agent_id}",
                                mapping={
                                    "status": health.get("status", "unknown"),
                                    "last_check": time.time(),
                                    "error": health.get("error", "")
                                }
                            )
                            
                except Exception as e:
                    logger.error(f"Health check failed for {agent_id}: {e}")
                    
            await asyncio.sleep(30)  # Check every 30 seconds
            
    async def cancel_workflow(self, workflow_id: str) -> bool:
        """
        Cancel a running workflow.
        
        Args:
            workflow_id: ID of the workflow to cancel
            
        Returns:
            True if cancelled successfully
        """
        if workflow_id not in self.active_workflows:
            return False
            
        # Send cancellation message to all agents
        await self.broadcast_message(
            AgentMessage(
                sender="orchestrator",
                message_type="workflow_cancel",
                payload={"workflow_id": workflow_id}
            )
        )
        
        self.active_workflows.discard(workflow_id)
        return True
        
    def register_workflow(self, name: str, workflow: 'Workflow') -> None:
        """Register a workflow definition."""
        self.workflows[name] = workflow
        logger.info(f"Registered workflow: {name}")
        
    async def get_metrics(self) -> Dict[str, Any]:
        """Get orchestrator metrics."""
        agent_metrics = {}
        
        for agent_id, agent in self.agents.items():
            agent_metrics[agent_id] = await agent.get_metrics()
            
        return {
            "active_workflows": len(self.active_workflows),
            "max_concurrent_workflows": self.max_concurrent_workflows,
            "registered_agents": len(self.agents),
            "agent_metrics": agent_metrics,
            "timestamp": datetime.utcnow().isoformat()
        }


class BaseAgent:
    """Base class for all agents."""
    
    def __init__(self, agent_id: str, capabilities: List[str]):
        """
        Initialize base agent.
        
        Args:
            agent_id: Unique identifier for the agent
            capabilities: List of agent capabilities
        """
        self.agent_id = agent_id
        self.capabilities = capabilities
        self.status = AgentStatus.IDLE
        self.orchestrator: Optional[AgentOrchestrator] = None
        self.metrics = {
            "messages_processed": 0,
            "errors": 0,
            "total_processing_time": 0.0
        }
        
    async def handle_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Handle incoming message.
        
        Args:
            message: Incoming message
            
        Returns:
            Response message if required
        """
        raise NotImplementedError
        
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform health check.
        
        Returns:
            Health status dictionary
        """
        return {
            "healthy": self.status != AgentStatus.ERROR,
            "status": self.status.value,
            "capabilities": self.capabilities,
            "metrics": self.metrics
        }
        
    async def get_metrics(self) -> Dict[str, Any]:
        """Get agent metrics."""
        return self.metrics.copy()
        

class Workflow:
    """Base class for workflow definitions."""
    
    def __init__(self, name: str, timeout: float = 300.0):
        """
        Initialize workflow.
        
        Args:
            name: Workflow name
            timeout: Workflow timeout in seconds
        """
        self.name = name
        self.timeout = timeout
        
    async def execute(
        self,
        workflow_id: str,
        data: Dict[str, Any],
        orchestrator: AgentOrchestrator
    ) -> WorkflowResult:
        """
        Execute the workflow.
        
        Args:
            workflow_id: Unique workflow execution ID
            data: Input data for the workflow
            orchestrator: Orchestrator instance
            
        Returns:
            WorkflowResult with execution details
        """
        raise NotImplementedError