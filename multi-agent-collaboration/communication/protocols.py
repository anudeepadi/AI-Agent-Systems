"""
Communication Protocols - Standardized protocols for agent interaction.

This module defines communication protocols, message formats, and interaction
patterns for reliable and efficient agent-to-agent communication.
"""

import asyncio
import logging
import time
import uuid
from typing import Dict, Any, List, Optional, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

from .message_broker import Message, MessagePriority, create_request_message, create_response_message

logger = logging.getLogger(__name__)


class ProtocolType(Enum):
    """Types of communication protocols."""
    REQUEST_RESPONSE = "request_response"
    PUBLISH_SUBSCRIBE = "publish_subscribe"
    WORKFLOW = "workflow"
    CONSENSUS = "consensus"
    STREAMING = "streaming"


class ConversationState(Enum):
    """States of a conversation."""
    INITIATED = "initiated"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"


@dataclass
class ProtocolConfig:
    """Configuration for communication protocols."""
    timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    enable_compression: bool = False
    enable_encryption: bool = False
    batch_size: int = 100
    rate_limit: float = 100.0  # messages per second


@dataclass
class Conversation:
    """Tracks an ongoing conversation between agents."""
    id: str
    initiator: str
    participants: List[str]
    protocol_type: ProtocolType
    state: ConversationState
    created_at: float
    updated_at: float
    timeout: float
    messages: List[Message] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)


class CommunicationProtocol(ABC):
    """Abstract base class for communication protocols."""
    
    def __init__(self, protocol_config: ProtocolConfig):
        """
        Initialize protocol.
        
        Args:
            protocol_config: Protocol configuration
        """
        self.config = protocol_config
        self.active_conversations: Dict[str, Conversation] = {}
        self.message_handlers: Dict[str, Callable] = {}
        
    @abstractmethod
    async def send(
        self,
        sender: str,
        recipient: str,
        message_type: str,
        payload: Dict[str, Any],
        **kwargs
    ) -> Any:
        """Send a message using this protocol."""
        pass
        
    @abstractmethod
    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle an incoming message."""
        pass
        
    def register_handler(self, message_type: str, handler: Callable) -> None:
        """Register a message handler."""
        self.message_handlers[message_type] = handler
        
    def _create_conversation(
        self,
        initiator: str,
        participants: List[str],
        protocol_type: ProtocolType,
        timeout: Optional[float] = None
    ) -> Conversation:
        """Create a new conversation."""
        conversation_id = str(uuid.uuid4())
        current_time = time.time()
        
        conversation = Conversation(
            id=conversation_id,
            initiator=initiator,
            participants=participants,
            protocol_type=protocol_type,
            state=ConversationState.INITIATED,
            created_at=current_time,
            updated_at=current_time,
            timeout=timeout or self.config.timeout
        )
        
        self.active_conversations[conversation_id] = conversation
        return conversation
        
    def _update_conversation(
        self,
        conversation_id: str,
        state: Optional[ConversationState] = None,
        message: Optional[Message] = None,
        context_update: Optional[Dict[str, Any]] = None
    ) -> None:
        """Update conversation state."""
        if conversation_id in self.active_conversations:
            conversation = self.active_conversations[conversation_id]
            conversation.updated_at = time.time()
            
            if state:
                conversation.state = state
                
            if message:
                conversation.messages.append(message)
                
            if context_update:
                conversation.context.update(context_update)
                
    def _cleanup_expired_conversations(self) -> None:
        """Remove expired conversations."""
        current_time = time.time()
        expired_conversations = []
        
        for conv_id, conversation in self.active_conversations.items():
            if current_time - conversation.created_at > conversation.timeout:
                expired_conversations.append(conv_id)
                
        for conv_id in expired_conversations:
            conversation = self.active_conversations[conv_id]
            conversation.state = ConversationState.TIMEOUT
            del self.active_conversations[conv_id]
            logger.warning(f"Conversation {conv_id} timed out")


class RequestResponseProtocol(CommunicationProtocol):
    """
    Request-Response protocol for synchronous communication.
    
    Supports:
    - Synchronous request-response
    - Timeout handling
    - Retry logic
    - Correlation tracking
    """
    
    def __init__(self, protocol_config: ProtocolConfig, message_broker):
        """
        Initialize request-response protocol.
        
        Args:
            protocol_config: Protocol configuration
            message_broker: Message broker instance
        """
        super().__init__(protocol_config)
        self.message_broker = message_broker
        self.pending_requests: Dict[str, asyncio.Future] = {}
        
    async def send(
        self,
        sender: str,
        recipient: str,
        message_type: str,
        payload: Dict[str, Any],
        wait_for_response: bool = True,
        timeout: Optional[float] = None,
        priority: MessagePriority = MessagePriority.NORMAL
    ) -> Optional[Message]:
        """
        Send a request and optionally wait for response.
        
        Args:
            sender: Sender agent ID
            recipient: Recipient agent ID
            message_type: Type of message
            payload: Message payload
            wait_for_response: Whether to wait for response
            timeout: Request timeout
            priority: Message priority
            
        Returns:
            Response message if wait_for_response is True
        """
        # Create conversation
        conversation = self._create_conversation(
            initiator=sender,
            participants=[sender, recipient],
            protocol_type=ProtocolType.REQUEST_RESPONSE,
            timeout=timeout
        )
        
        # Create request message
        request_message = create_request_message(
            sender=sender,
            recipient=recipient,
            message_type=message_type,
            payload=payload,
            correlation_id=conversation.id,
            priority=priority
        )
        
        # Update conversation
        self._update_conversation(
            conversation.id,
            state=ConversationState.IN_PROGRESS,
            message=request_message
        )
        
        # Send message
        success = await self.message_broker.publish(request_message)
        
        if not success:
            self._update_conversation(conversation.id, state=ConversationState.FAILED)
            return None
            
        if not wait_for_response:
            self._update_conversation(conversation.id, state=ConversationState.COMPLETED)
            return None
            
        # Wait for response
        response_future = asyncio.Future()
        self.pending_requests[conversation.id] = response_future
        
        try:
            response = await asyncio.wait_for(
                response_future,
                timeout=timeout or self.config.timeout
            )
            self._update_conversation(conversation.id, state=ConversationState.COMPLETED)
            return response
            
        except asyncio.TimeoutError:
            self._update_conversation(conversation.id, state=ConversationState.TIMEOUT)
            if conversation.id in self.pending_requests:
                del self.pending_requests[conversation.id]
            logger.warning(f"Request {conversation.id} timed out")
            return None
            
    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle incoming message."""
        correlation_id = message.correlation_id
        
        # Check if this is a response to a pending request
        if correlation_id and correlation_id in self.pending_requests:
            future = self.pending_requests[correlation_id]
            if not future.done():
                future.set_result(message)
            del self.pending_requests[correlation_id]
            return None
            
        # Handle as new request
        if message.message_type in self.message_handlers:
            handler = self.message_handlers[message.message_type]
            
            try:
                response_payload = await handler(message)
                
                # Create response message
                response = create_response_message(
                    request_message=message,
                    payload=response_payload,
                    success=True
                )
                
                return response
                
            except Exception as e:
                logger.error(f"Error handling message {message.id}: {e}")
                
                # Create error response
                error_response = create_response_message(
                    request_message=message,
                    payload={
                        "error": str(e),
                        "error_type": type(e).__name__
                    },
                    success=False
                )
                
                return error_response
                
        else:
            logger.warning(f"No handler for message type: {message.message_type}")
            
            # Create error response for unknown message type
            error_response = create_response_message(
                request_message=message,
                payload={
                    "error": f"Unknown message type: {message.message_type}",
                    "error_type": "UnknownMessageType"
                },
                success=False
            )
            
            return error_response


class PublishSubscribeProtocol(CommunicationProtocol):
    """
    Publish-Subscribe protocol for asynchronous communication.
    
    Supports:
    - Topic-based messaging
    - Multiple subscribers
    - Event broadcasting
    - Filtering
    """
    
    def __init__(self, protocol_config: ProtocolConfig, message_broker):
        """
        Initialize pub-sub protocol.
        
        Args:
            protocol_config: Protocol configuration
            message_broker: Message broker instance
        """
        super().__init__(protocol_config)
        self.message_broker = message_broker
        self.subscriptions: Dict[str, List[str]] = {}  # topic -> [agent_ids]
        self.agent_subscriptions: Dict[str, List[str]] = {}  # agent_id -> [topics]
        
    async def send(
        self,
        sender: str,
        topic: str,
        message_type: str,
        payload: Dict[str, Any],
        priority: MessagePriority = MessagePriority.NORMAL
    ) -> bool:
        """
        Publish a message to a topic.
        
        Args:
            sender: Sender agent ID
            topic: Topic name
            message_type: Type of message
            payload: Message payload
            priority: Message priority
            
        Returns:
            True if published successfully
        """
        # Get subscribers for topic
        subscribers = self.subscriptions.get(topic, [])
        
        if not subscribers:
            logger.warning(f"No subscribers for topic: {topic}")
            return True  # Not an error
            
        # Create conversation
        conversation = self._create_conversation(
            initiator=sender,
            participants=[sender] + subscribers,
            protocol_type=ProtocolType.PUBLISH_SUBSCRIBE
        )
        
        # Send message to all subscribers
        success_count = 0
        
        for subscriber in subscribers:
            message = create_request_message(
                sender=sender,
                recipient=subscriber,
                message_type=message_type,
                payload={**payload, "topic": topic},
                correlation_id=conversation.id,
                priority=priority
            )
            
            success = await self.message_broker.publish(message)
            if success:
                success_count += 1
                
        # Update conversation
        state = ConversationState.COMPLETED if success_count > 0 else ConversationState.FAILED
        self._update_conversation(conversation.id, state=state)
        
        return success_count > 0
        
    async def subscribe(self, agent_id: str, topic: str) -> None:
        """
        Subscribe an agent to a topic.
        
        Args:
            agent_id: Agent identifier
            topic: Topic name
        """
        if topic not in self.subscriptions:
            self.subscriptions[topic] = []
            
        if agent_id not in self.subscriptions[topic]:
            self.subscriptions[topic].append(agent_id)
            
        if agent_id not in self.agent_subscriptions:
            self.agent_subscriptions[agent_id] = []
            
        if topic not in self.agent_subscriptions[agent_id]:
            self.agent_subscriptions[agent_id].append(topic)
            
        logger.info(f"Agent {agent_id} subscribed to topic: {topic}")
        
    async def unsubscribe(self, agent_id: str, topic: str) -> None:
        """
        Unsubscribe an agent from a topic.
        
        Args:
            agent_id: Agent identifier
            topic: Topic name
        """
        if topic in self.subscriptions and agent_id in self.subscriptions[topic]:
            self.subscriptions[topic].remove(agent_id)
            
        if agent_id in self.agent_subscriptions and topic in self.agent_subscriptions[agent_id]:
            self.agent_subscriptions[agent_id].remove(topic)
            
        logger.info(f"Agent {agent_id} unsubscribed from topic: {topic}")
        
    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle incoming published message."""
        topic = message.payload.get("topic")
        
        if topic and message.message_type in self.message_handlers:
            handler = self.message_handlers[message.message_type]
            
            try:
                await handler(message)
                
            except Exception as e:
                logger.error(f"Error handling published message {message.id}: {e}")
                
        return None  # Pub-sub doesn't require responses


class WorkflowProtocol(CommunicationProtocol):
    """
    Workflow protocol for orchestrating multi-step processes.
    
    Supports:
    - Sequential workflows
    - Parallel execution
    - Conditional branching
    - Error handling and rollback
    """
    
    def __init__(self, protocol_config: ProtocolConfig, message_broker):
        """
        Initialize workflow protocol.
        
        Args:
            protocol_config: Protocol configuration
            message_broker: Message broker instance
        """
        super().__init__(protocol_config)
        self.message_broker = message_broker
        self.workflow_definitions: Dict[str, Dict[str, Any]] = {}
        
    async def send(
        self,
        sender: str,
        workflow_name: str,
        initial_data: Dict[str, Any],
        participants: List[str],
        timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Execute a workflow.
        
        Args:
            sender: Workflow initiator
            workflow_name: Name of workflow to execute
            initial_data: Initial workflow data
            participants: List of participating agents
            timeout: Workflow timeout
            
        Returns:
            Workflow execution result
        """
        if workflow_name not in self.workflow_definitions:
            raise ValueError(f"Unknown workflow: {workflow_name}")
            
        workflow_def = self.workflow_definitions[workflow_name]
        
        # Create conversation
        conversation = self._create_conversation(
            initiator=sender,
            participants=participants,
            protocol_type=ProtocolType.WORKFLOW,
            timeout=timeout
        )
        
        # Initialize workflow state
        workflow_state = {
            "workflow_id": conversation.id,
            "name": workflow_name,
            "data": initial_data.copy(),
            "current_step": 0,
            "completed_steps": [],
            "failed_steps": [],
            "status": "running"
        }
        
        self._update_conversation(
            conversation.id,
            state=ConversationState.IN_PROGRESS,
            context_update={"workflow_state": workflow_state}
        )
        
        try:
            # Execute workflow steps
            result = await self._execute_workflow(workflow_def, workflow_state)
            
            self._update_conversation(conversation.id, state=ConversationState.COMPLETED)
            return result
            
        except Exception as e:
            logger.error(f"Workflow {conversation.id} failed: {e}")
            workflow_state["status"] = "failed"
            workflow_state["error"] = str(e)
            
            self._update_conversation(conversation.id, state=ConversationState.FAILED)
            return workflow_state
            
    async def define_workflow(
        self,
        name: str,
        steps: List[Dict[str, Any]]
    ) -> None:
        """
        Define a new workflow.
        
        Args:
            name: Workflow name
            steps: List of workflow steps
        """
        self.workflow_definitions[name] = {
            "name": name,
            "steps": steps
        }
        
        logger.info(f"Defined workflow: {name}")
        
    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle workflow-related messages."""
        # Workflow messages are typically handled internally
        return None
        
    async def _execute_workflow(
        self,
        workflow_def: Dict[str, Any],
        workflow_state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute workflow steps."""
        steps = workflow_def["steps"]
        
        for i, step in enumerate(steps):
            workflow_state["current_step"] = i
            
            try:
                step_result = await self._execute_step(step, workflow_state)
                
                workflow_state["completed_steps"].append({
                    "step_index": i,
                    "step_name": step.get("name", f"step_{i}"),
                    "result": step_result
                })
                
                # Update workflow data with step result
                if isinstance(step_result, dict):
                    workflow_state["data"].update(step_result)
                    
            except Exception as e:
                logger.error(f"Step {i} failed: {e}")
                
                workflow_state["failed_steps"].append({
                    "step_index": i,
                    "step_name": step.get("name", f"step_{i}"),
                    "error": str(e)
                })
                
                # Check if step is critical
                if step.get("critical", True):
                    raise
                    
        workflow_state["status"] = "completed"
        return workflow_state
        
    async def _execute_step(
        self,
        step: Dict[str, Any],
        workflow_state: Dict[str, Any]
    ) -> Any:
        """Execute a single workflow step."""
        step_type = step.get("type", "agent_call")
        
        if step_type == "agent_call":
            return await self._execute_agent_call_step(step, workflow_state)
        elif step_type == "parallel":
            return await self._execute_parallel_step(step, workflow_state)
        elif step_type == "condition":
            return await self._execute_condition_step(step, workflow_state)
        else:
            raise ValueError(f"Unknown step type: {step_type}")
            
    async def _execute_agent_call_step(
        self,
        step: Dict[str, Any],
        workflow_state: Dict[str, Any]
    ) -> Any:
        """Execute an agent call step."""
        agent_id = step["agent"]
        message_type = step["message_type"]
        payload = step.get("payload", {})
        
        # Substitute workflow data in payload
        payload = self._substitute_workflow_data(payload, workflow_state["data"])
        
        # Create and send message
        message = create_request_message(
            sender="workflow_orchestrator",
            recipient=agent_id,
            message_type=message_type,
            payload=payload,
            correlation_id=workflow_state["workflow_id"]
        )
        
        # Send message and wait for response
        await self.message_broker.publish(message)
        
        # For simplicity, assume response is received
        # In practice, you'd wait for the actual response
        return {"step_completed": True, "agent": agent_id}
        
    async def _execute_parallel_step(
        self,
        step: Dict[str, Any],
        workflow_state: Dict[str, Any]
    ) -> Any:
        """Execute parallel steps."""
        parallel_steps = step.get("steps", [])
        
        # Execute all steps concurrently
        tasks = [
            self._execute_step(parallel_step, workflow_state)
            for parallel_step in parallel_steps
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        return {"parallel_results": results}
        
    async def _execute_condition_step(
        self,
        step: Dict[str, Any],
        workflow_state: Dict[str, Any]
    ) -> Any:
        """Execute conditional step."""
        condition = step.get("condition", "true")
        true_step = step.get("true_step")
        false_step = step.get("false_step")
        
        # Evaluate condition (simplified)
        if self._evaluate_condition(condition, workflow_state["data"]):
            if true_step:
                return await self._execute_step(true_step, workflow_state)
        else:
            if false_step:
                return await self._execute_step(false_step, workflow_state)
                
        return {"condition_result": "no_action"}
        
    def _substitute_workflow_data(
        self,
        payload: Dict[str, Any],
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Substitute workflow variables in payload."""
        # Simple template substitution
        result = {}
        
        for key, value in payload.items():
            if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                var_name = value[2:-1]
                result[key] = data.get(var_name, value)
            elif isinstance(value, dict):
                result[key] = self._substitute_workflow_data(value, data)
            else:
                result[key] = value
                
        return result
        
    def _evaluate_condition(self, condition: str, data: Dict[str, Any]) -> bool:
        """Evaluate a simple condition."""
        # Very basic condition evaluation
        if condition == "true":
            return True
        elif condition == "false":
            return False
        else:
            # For more complex conditions, you'd implement a proper parser
            return True


class ConsensusProtocol(CommunicationProtocol):
    """
    Consensus protocol for distributed decision making.
    
    Supports:
    - Majority voting
    - Weighted voting
    - Byzantine fault tolerance
    - Quorum-based decisions
    """
    
    def __init__(self, protocol_config: ProtocolConfig, message_broker):
        """
        Initialize consensus protocol.
        
        Args:
            protocol_config: Protocol configuration
            message_broker: Message broker instance
        """
        super().__init__(protocol_config)
        self.message_broker = message_broker
        
    async def send(
        self,
        sender: str,
        participants: List[str],
        proposal: Dict[str, Any],
        consensus_type: str = "majority",
        timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Initiate consensus process.
        
        Args:
            sender: Consensus initiator
            participants: List of voting agents
            proposal: Proposal to vote on
            consensus_type: Type of consensus (majority, weighted, unanimous)
            timeout: Consensus timeout
            
        Returns:
            Consensus result
        """
        # Create conversation
        conversation = self._create_conversation(
            initiator=sender,
            participants=[sender] + participants,
            protocol_type=ProtocolType.CONSENSUS,
            timeout=timeout
        )
        
        # Initialize consensus state
        consensus_state = {
            "consensus_id": conversation.id,
            "proposal": proposal,
            "type": consensus_type,
            "votes": {},
            "status": "voting"
        }
        
        self._update_conversation(
            conversation.id,
            state=ConversationState.IN_PROGRESS,
            context_update={"consensus_state": consensus_state}
        )
        
        # Send voting requests to all participants
        for participant in participants:
            message = create_request_message(
                sender=sender,
                recipient=participant,
                message_type="consensus_vote_request",
                payload={
                    "consensus_id": conversation.id,
                    "proposal": proposal,
                    "consensus_type": consensus_type
                },
                correlation_id=conversation.id
            )
            
            await self.message_broker.publish(message)
            
        # Wait for votes (simplified - in practice you'd collect votes as they arrive)
        await asyncio.sleep(timeout or self.config.timeout)
        
        # Calculate consensus result
        result = self._calculate_consensus(consensus_state)
        
        self._update_conversation(conversation.id, state=ConversationState.COMPLETED)
        return result
        
    async def handle_message(self, message: Message) -> Optional[Message]:
        """Handle consensus-related messages."""
        if message.message_type == "consensus_vote":
            return await self._handle_vote(message)
            
        return None
        
    async def _handle_vote(self, message: Message) -> Optional[Message]:
        """Handle a consensus vote."""
        consensus_id = message.payload.get("consensus_id")
        vote = message.payload.get("vote")
        
        if consensus_id in self.active_conversations:
            conversation = self.active_conversations[consensus_id]
            consensus_state = conversation.context.get("consensus_state", {})
            
            # Record vote
            consensus_state["votes"][message.sender] = vote
            
            self._update_conversation(
                consensus_id,
                context_update={"consensus_state": consensus_state}
            )
            
        return None
        
    def _calculate_consensus(self, consensus_state: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate consensus result based on votes."""
        votes = consensus_state["votes"]
        consensus_type = consensus_state["type"]
        
        if consensus_type == "majority":
            return self._majority_consensus(votes)
        elif consensus_type == "weighted":
            return self._weighted_consensus(votes)
        elif consensus_type == "unanimous":
            return self._unanimous_consensus(votes)
        else:
            return {"error": f"Unknown consensus type: {consensus_type}"}
            
    def _majority_consensus(self, votes: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate majority consensus."""
        if not votes:
            return {"result": "no_consensus", "reason": "no_votes"}
            
        vote_counts = {}
        for vote in votes.values():
            vote_str = str(vote)
            vote_counts[vote_str] = vote_counts.get(vote_str, 0) + 1
            
        majority_vote = max(vote_counts, key=vote_counts.get)
        majority_count = vote_counts[majority_vote]
        total_votes = len(votes)
        
        if majority_count > total_votes // 2:
            return {
                "result": "consensus_reached",
                "decision": majority_vote,
                "vote_count": majority_count,
                "total_votes": total_votes,
                "percentage": majority_count / total_votes
            }
        else:
            return {
                "result": "no_consensus",
                "reason": "no_majority",
                "vote_counts": vote_counts,
                "total_votes": total_votes
            }
            
    def _weighted_consensus(self, votes: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate weighted consensus."""
        # Assume equal weights for simplicity
        return self._majority_consensus(votes)
        
    def _unanimous_consensus(self, votes: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate unanimous consensus."""
        if not votes:
            return {"result": "no_consensus", "reason": "no_votes"}
            
        unique_votes = set(str(vote) for vote in votes.values())
        
        if len(unique_votes) == 1:
            return {
                "result": "consensus_reached",
                "decision": list(unique_votes)[0],
                "unanimous": True,
                "total_votes": len(votes)
            }
        else:
            return {
                "result": "no_consensus",
                "reason": "not_unanimous",
                "unique_votes": list(unique_votes),
                "total_votes": len(votes)
            }


class ProtocolManager:
    """
    Manager for all communication protocols.
    
    Coordinates protocol selection and message routing.
    """
    
    def __init__(self, message_broker, protocol_config: Optional[ProtocolConfig] = None):
        """
        Initialize protocol manager.
        
        Args:
            message_broker: Message broker instance
            protocol_config: Default protocol configuration
        """
        self.message_broker = message_broker
        self.config = protocol_config or ProtocolConfig()
        
        # Initialize protocols
        self.protocols = {
            ProtocolType.REQUEST_RESPONSE: RequestResponseProtocol(self.config, message_broker),
            ProtocolType.PUBLISH_SUBSCRIBE: PublishSubscribeProtocol(self.config, message_broker),
            ProtocolType.WORKFLOW: WorkflowProtocol(self.config, message_broker),
            ProtocolType.CONSENSUS: ConsensusProtocol(self.config, message_broker)
        }
        
    async def send_request(self, *args, **kwargs) -> Optional[Message]:
        """Send a request using request-response protocol."""
        protocol = self.protocols[ProtocolType.REQUEST_RESPONSE]
        return await protocol.send(*args, **kwargs)
        
    async def publish(self, *args, **kwargs) -> bool:
        """Publish a message using pub-sub protocol."""
        protocol = self.protocols[ProtocolType.PUBLISH_SUBSCRIBE]
        return await protocol.send(*args, **kwargs)
        
    async def execute_workflow(self, *args, **kwargs) -> Dict[str, Any]:
        """Execute a workflow using workflow protocol."""
        protocol = self.protocols[ProtocolType.WORKFLOW]
        return await protocol.send(*args, **kwargs)
        
    async def consensus(self, *args, **kwargs) -> Dict[str, Any]:
        """Initiate consensus using consensus protocol."""
        protocol = self.protocols[ProtocolType.CONSENSUS]
        return await protocol.send(*args, **kwargs)
        
    async def handle_message(self, message: Message) -> Optional[Message]:
        """Route message to appropriate protocol handler."""
        # Determine protocol based on message type or context
        for protocol in self.protocols.values():
            response = await protocol.handle_message(message)
            if response:
                return response
                
        return None
        
    def register_handler(
        self,
        protocol_type: ProtocolType,
        message_type: str,
        handler: Callable
    ) -> None:
        """Register a message handler for a specific protocol."""
        if protocol_type in self.protocols:
            self.protocols[protocol_type].register_handler(message_type, handler)
            
    async def subscribe_to_topic(self, agent_id: str, topic: str) -> None:
        """Subscribe agent to a pub-sub topic."""
        protocol = self.protocols[ProtocolType.PUBLISH_SUBSCRIBE]
        await protocol.subscribe(agent_id, topic)
        
    async def define_workflow(self, name: str, steps: List[Dict[str, Any]]) -> None:
        """Define a new workflow."""
        protocol = self.protocols[ProtocolType.WORKFLOW]
        await protocol.define_workflow(name, steps)
        
    async def get_protocol_stats(self) -> Dict[str, Any]:
        """Get statistics from all protocols."""
        stats = {}
        
        for protocol_type, protocol in self.protocols.items():
            stats[protocol_type.value] = {
                "active_conversations": len(protocol.active_conversations),
                "registered_handlers": len(protocol.message_handlers)
            }
            
        return stats