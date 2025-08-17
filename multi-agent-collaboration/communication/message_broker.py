"""
Message Broker - Redis-based pub/sub system for inter-agent communication.

This module provides a robust message broker implementation using Redis
for handling high-throughput message passing between agents with features
like message persistence, routing, and monitoring.
"""

import asyncio
import json
import logging
import time
import uuid
from typing import Dict, Any, List, Optional, Callable, Set
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import redis.asyncio as redis

logger = logging.getLogger(__name__)


class MessagePriority(Enum):
    """Message priority levels."""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class Message:
    """Standard message structure for agent communication."""
    id: str
    sender: str
    recipient: str
    message_type: str
    payload: Dict[str, Any]
    timestamp: float
    correlation_id: Optional[str] = None
    priority: MessagePriority = MessagePriority.NORMAL
    ttl: int = 3600  # Time to live in seconds
    retry_count: int = 0
    max_retries: int = 3


@dataclass
class MessageStats:
    """Message broker statistics."""
    total_sent: int = 0
    total_received: int = 0
    total_failed: int = 0
    total_retries: int = 0
    average_latency: float = 0.0
    throughput_per_second: float = 0.0


class MessageBroker:
    """
    Redis-based message broker for agent communication.
    
    Features:
    - Pub/Sub messaging
    - Message persistence
    - Priority queues
    - Dead letter queues
    - Message routing
    - Performance monitoring
    - Circuit breaker pattern
    """
    
    def __init__(
        self,
        redis_url: str = "redis://localhost:6379",
        message_retention: int = 86400,  # 24 hours
        max_queue_size: int = 10000,
        enable_persistence: bool = True
    ):
        """
        Initialize message broker.
        
        Args:
            redis_url: Redis connection URL
            message_retention: Message retention period in seconds
            max_queue_size: Maximum queue size per agent
            enable_persistence: Enable message persistence
        """
        self.redis_url = redis_url
        self.message_retention = message_retention
        self.max_queue_size = max_queue_size
        self.enable_persistence = enable_persistence
        
        self.redis_client: Optional[redis.Redis] = None
        self.pubsub: Optional[redis.client.PubSub] = None
        self.subscribers: Dict[str, List[Callable]] = {}
        self.message_handlers: Dict[str, Callable] = {}
        self.stats = MessageStats()
        self.running = False
        
        # Circuit breaker
        self.circuit_breaker_failures = 0
        self.circuit_breaker_threshold = 5
        self.circuit_breaker_timeout = 30
        self.circuit_breaker_last_failure = 0
        
    async def initialize(self) -> None:
        """Initialize Redis connections and start background tasks."""
        logger.info("Initializing Message Broker")
        
        try:
            self.redis_client = await redis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_keepalive=True,
                socket_keepalive_options={}
            )
            
            # Test connection
            await self.redis_client.ping()
            
            self.pubsub = self.redis_client.pubsub()
            self.running = True
            
            # Start background tasks
            asyncio.create_task(self._message_processor())
            asyncio.create_task(self._cleanup_expired_messages())
            asyncio.create_task(self._stats_collector())
            
            logger.info("Message Broker initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize message broker: {e}")
            raise
            
    async def shutdown(self) -> None:
        """Gracefully shutdown the message broker."""
        logger.info("Shutting down Message Broker")
        self.running = False
        
        if self.pubsub:
            await self.pubsub.close()
            
        if self.redis_client:
            await self.redis_client.close()
            
    async def publish(
        self,
        message: Message,
        persistent: bool = None
    ) -> bool:
        """
        Publish a message to the broker.
        
        Args:
            message: Message to publish
            persistent: Override persistence setting
            
        Returns:
            True if message was published successfully
        """
        if not self.redis_client or not self.running:
            logger.error("Message broker not initialized")
            return False
            
        # Check circuit breaker
        if self._is_circuit_breaker_open():
            logger.warning("Circuit breaker is open, rejecting message")
            return False
            
        try:
            start_time = time.time()
            
            # Create message data
            message_data = {
                "id": message.id,
                "sender": message.sender,
                "recipient": message.recipient,
                "message_type": message.message_type,
                "payload": message.payload,
                "timestamp": message.timestamp,
                "correlation_id": message.correlation_id,
                "priority": message.priority.value,
                "ttl": message.ttl,
                "retry_count": message.retry_count,
                "max_retries": message.max_retries
            }
            
            # Publish to pub/sub channel
            channel = f"agent:{message.recipient}"
            await self.redis_client.publish(channel, json.dumps(message_data))
            
            # Store in persistent queue if enabled
            if persistent or (persistent is None and self.enable_persistence):
                await self._store_persistent_message(message)
                
            # Add to priority queue
            await self._add_to_priority_queue(message)
            
            # Update statistics
            latency = time.time() - start_time
            self.stats.total_sent += 1
            self._update_average_latency(latency)
            
            logger.debug(f"Published message {message.id} to {message.recipient}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to publish message: {e}")
            self._record_circuit_breaker_failure()
            return False
            
    async def subscribe(
        self,
        agent_id: str,
        handler: Callable[[Message], None]
    ) -> None:
        """
        Subscribe an agent to receive messages.
        
        Args:
            agent_id: Agent identifier
            handler: Message handler function
        """
        if agent_id not in self.subscribers:
            self.subscribers[agent_id] = []
            
        self.subscribers[agent_id].append(handler)
        self.message_handlers[agent_id] = handler
        
        # Subscribe to Redis channel
        if self.pubsub:
            await self.pubsub.subscribe(f"agent:{agent_id}")
            
        logger.info(f"Agent {agent_id} subscribed to messages")
        
    async def unsubscribe(self, agent_id: str) -> None:
        """
        Unsubscribe an agent from receiving messages.
        
        Args:
            agent_id: Agent identifier
        """
        if agent_id in self.subscribers:
            del self.subscribers[agent_id]
            
        if agent_id in self.message_handlers:
            del self.message_handlers[agent_id]
            
        # Unsubscribe from Redis channel
        if self.pubsub:
            await self.pubsub.unsubscribe(f"agent:{agent_id}")
            
        logger.info(f"Agent {agent_id} unsubscribed from messages")
        
    async def get_pending_messages(
        self,
        agent_id: str,
        limit: int = 100
    ) -> List[Message]:
        """
        Get pending messages for an agent.
        
        Args:
            agent_id: Agent identifier
            limit: Maximum number of messages to retrieve
            
        Returns:
            List of pending messages
        """
        if not self.redis_client:
            return []
            
        try:
            # Get messages from priority queue
            queue_key = f"queue:{agent_id}"
            message_ids = await self.redis_client.zrange(
                queue_key, 0, limit - 1, withscores=False
            )
            
            messages = []
            for message_id in message_ids:
                message_data = await self.redis_client.hget(
                    f"message:{message_id}", "data"
                )
                
                if message_data:
                    data = json.loads(message_data)
                    message = Message(
                        id=data["id"],
                        sender=data["sender"],
                        recipient=data["recipient"],
                        message_type=data["message_type"],
                        payload=data["payload"],
                        timestamp=data["timestamp"],
                        correlation_id=data.get("correlation_id"),
                        priority=MessagePriority(data.get("priority", 1)),
                        ttl=data.get("ttl", 3600),
                        retry_count=data.get("retry_count", 0),
                        max_retries=data.get("max_retries", 3)
                    )
                    messages.append(message)
                    
            return messages
            
        except Exception as e:
            logger.error(f"Failed to get pending messages: {e}")
            return []
            
    async def acknowledge_message(self, message_id: str, agent_id: str) -> bool:
        """
        Acknowledge successful processing of a message.
        
        Args:
            message_id: Message identifier
            agent_id: Agent identifier
            
        Returns:
            True if acknowledged successfully
        """
        if not self.redis_client:
            return False
            
        try:
            # Remove from priority queue
            queue_key = f"queue:{agent_id}"
            await self.redis_client.zrem(queue_key, message_id)
            
            # Remove from persistent storage
            await self.redis_client.delete(f"message:{message_id}")
            
            self.stats.total_received += 1
            logger.debug(f"Acknowledged message {message_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to acknowledge message: {e}")
            return False
            
    async def reject_message(
        self,
        message_id: str,
        agent_id: str,
        requeue: bool = True
    ) -> bool:
        """
        Reject a message and optionally requeue for retry.
        
        Args:
            message_id: Message identifier
            agent_id: Agent identifier
            requeue: Whether to requeue for retry
            
        Returns:
            True if rejected successfully
        """
        if not self.redis_client:
            return False
            
        try:
            if requeue:
                # Get message data
                message_data = await self.redis_client.hget(
                    f"message:{message_id}", "data"
                )
                
                if message_data:
                    data = json.loads(message_data)
                    retry_count = data.get("retry_count", 0) + 1
                    max_retries = data.get("max_retries", 3)
                    
                    if retry_count <= max_retries:
                        # Update retry count and requeue
                        data["retry_count"] = retry_count
                        message = Message(**data)
                        
                        # Add delay for retry
                        delay = min(retry_count * 2, 60)  # Exponential backoff, max 60s
                        retry_time = time.time() + delay
                        
                        await self.redis_client.zadd(
                            f"queue:{agent_id}",
                            {message_id: retry_time}
                        )
                        
                        await self.redis_client.hset(
                            f"message:{message_id}",
                            "data",
                            json.dumps(data)
                        )
                        
                        self.stats.total_retries += 1
                        logger.debug(f"Requeued message {message_id} for retry {retry_count}")
                        
                    else:
                        # Move to dead letter queue
                        await self._move_to_dead_letter_queue(message_id, data)
                        self.stats.total_failed += 1
                        
            else:
                # Remove from queue
                await self.redis_client.zrem(f"queue:{agent_id}", message_id)
                await self.redis_client.delete(f"message:{message_id}")
                
            return True
            
        except Exception as e:
            logger.error(f"Failed to reject message: {e}")
            return False
            
    async def get_stats(self) -> Dict[str, Any]:
        """Get message broker statistics."""
        return {
            "total_sent": self.stats.total_sent,
            "total_received": self.stats.total_received,
            "total_failed": self.stats.total_failed,
            "total_retries": self.stats.total_retries,
            "average_latency": self.stats.average_latency,
            "throughput_per_second": self.stats.throughput_per_second,
            "active_subscribers": len(self.subscribers),
            "circuit_breaker_failures": self.circuit_breaker_failures,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    async def get_queue_stats(self, agent_id: str) -> Dict[str, Any]:
        """Get queue statistics for a specific agent."""
        if not self.redis_client:
            return {}
            
        try:
            queue_key = f"queue:{agent_id}"
            queue_size = await self.redis_client.zcard(queue_key)
            
            # Get oldest and newest message timestamps
            oldest = await self.redis_client.zrange(queue_key, 0, 0, withscores=True)
            newest = await self.redis_client.zrange(queue_key, -1, -1, withscores=True)
            
            oldest_timestamp = oldest[0][1] if oldest else 0
            newest_timestamp = newest[0][1] if newest else 0
            
            return {
                "agent_id": agent_id,
                "queue_size": queue_size,
                "oldest_message_age": time.time() - oldest_timestamp if oldest_timestamp > 0 else 0,
                "newest_message_age": time.time() - newest_timestamp if newest_timestamp > 0 else 0,
                "is_subscribed": agent_id in self.subscribers
            }
            
        except Exception as e:
            logger.error(f"Failed to get queue stats: {e}")
            return {}
            
    async def _store_persistent_message(self, message: Message) -> None:
        """Store message in persistent storage."""
        if not self.redis_client:
            return
            
        message_data = asdict(message)
        message_data["priority"] = message.priority.value
        
        # Store message data
        await self.redis_client.hset(
            f"message:{message.id}",
            mapping={
                "data": json.dumps(message_data),
                "created_at": time.time()
            }
        )
        
        # Set expiration
        await self.redis_client.expire(
            f"message:{message.id}",
            message.ttl
        )
        
    async def _add_to_priority_queue(self, message: Message) -> None:
        """Add message to priority queue."""
        if not self.redis_client:
            return
            
        # Calculate priority score (higher priority = lower score for Redis sorted set)
        priority_score = time.time() - (message.priority.value * 1000)
        
        queue_key = f"queue:{message.recipient}"
        await self.redis_client.zadd(queue_key, {message.id: priority_score})
        
        # Trim queue if it exceeds max size
        queue_size = await self.redis_client.zcard(queue_key)
        if queue_size > self.max_queue_size:
            # Remove oldest messages
            await self.redis_client.zremrangebyrank(
                queue_key, 0, queue_size - self.max_queue_size - 1
            )
            
    async def _move_to_dead_letter_queue(self, message_id: str, message_data: Dict[str, Any]) -> None:
        """Move failed message to dead letter queue."""
        if not self.redis_client:
            return
            
        dlq_key = "dead_letter_queue"
        await self.redis_client.zadd(dlq_key, {message_id: time.time()})
        
        # Store reason for failure
        message_data["failure_reason"] = "max_retries_exceeded"
        message_data["failed_at"] = time.time()
        
        await self.redis_client.hset(
            f"dlq_message:{message_id}",
            "data",
            json.dumps(message_data)
        )
        
        logger.warning(f"Moved message {message_id} to dead letter queue")
        
    async def _message_processor(self) -> None:
        """Background task to process pub/sub messages."""
        if not self.pubsub:
            return
            
        logger.info("Starting message processor")
        
        while self.running:
            try:
                message = await self.pubsub.get_message(
                    ignore_subscribe_messages=True,
                    timeout=1.0
                )
                
                if message and message["type"] == "message":
                    await self._handle_pubsub_message(message)
                    
            except Exception as e:
                logger.error(f"Error in message processor: {e}")
                await asyncio.sleep(1)
                
        logger.info("Message processor stopped")
        
    async def _handle_pubsub_message(self, redis_message: Dict[str, Any]) -> None:
        """Handle incoming pub/sub message."""
        try:
            channel = redis_message["channel"]
            data = json.loads(redis_message["data"])
            
            # Extract agent ID from channel
            agent_id = channel.split(":")[-1]
            
            # Create message object
            message = Message(
                id=data["id"],
                sender=data["sender"],
                recipient=data["recipient"],
                message_type=data["message_type"],
                payload=data["payload"],
                timestamp=data["timestamp"],
                correlation_id=data.get("correlation_id"),
                priority=MessagePriority(data.get("priority", 1)),
                ttl=data.get("ttl", 3600),
                retry_count=data.get("retry_count", 0),
                max_retries=data.get("max_retries", 3)
            )
            
            # Call message handler if available
            if agent_id in self.message_handlers:
                handler = self.message_handlers[agent_id]
                await asyncio.create_task(handler(message))
            else:
                logger.warning(f"No handler for agent {agent_id}")
                
        except Exception as e:
            logger.error(f"Error handling pub/sub message: {e}")
            
    async def _cleanup_expired_messages(self) -> None:
        """Background task to cleanup expired messages."""
        logger.info("Starting message cleanup task")
        
        while self.running:
            try:
                if self.redis_client:
                    # Clean up expired messages from all queues
                    current_time = time.time()
                    
                    # Get all queue keys
                    queue_keys = await self.redis_client.keys("queue:*")
                    
                    for queue_key in queue_keys:
                        # Remove expired messages (score < current_time - retention)
                        min_score = current_time - self.message_retention
                        await self.redis_client.zremrangebyscore(
                            queue_key, "-inf", min_score
                        )
                        
                    # Clean up dead letter queue
                    dlq_key = "dead_letter_queue"
                    min_dlq_score = current_time - (self.message_retention * 2)
                    await self.redis_client.zremrangebyscore(
                        dlq_key, "-inf", min_dlq_score
                    )
                    
            except Exception as e:
                logger.error(f"Error in cleanup task: {e}")
                
            await asyncio.sleep(300)  # Run every 5 minutes
            
        logger.info("Message cleanup task stopped")
        
    async def _stats_collector(self) -> None:
        """Background task to collect performance statistics."""
        logger.info("Starting stats collector")
        last_sent = 0
        last_time = time.time()
        
        while self.running:
            try:
                current_time = time.time()
                time_delta = current_time - last_time
                
                if time_delta >= 60:  # Update every minute
                    sent_delta = self.stats.total_sent - last_sent
                    self.stats.throughput_per_second = sent_delta / time_delta
                    
                    last_sent = self.stats.total_sent
                    last_time = current_time
                    
            except Exception as e:
                logger.error(f"Error in stats collector: {e}")
                
            await asyncio.sleep(10)
            
        logger.info("Stats collector stopped")
        
    def _update_average_latency(self, latency: float) -> None:
        """Update average latency with exponential moving average."""
        alpha = 0.1  # Smoothing factor
        if self.stats.average_latency == 0:
            self.stats.average_latency = latency
        else:
            self.stats.average_latency = (
                alpha * latency + (1 - alpha) * self.stats.average_latency
            )
            
    def _is_circuit_breaker_open(self) -> bool:
        """Check if circuit breaker is open."""
        if self.circuit_breaker_failures >= self.circuit_breaker_threshold:
            if time.time() - self.circuit_breaker_last_failure < self.circuit_breaker_timeout:
                return True
            else:
                # Reset circuit breaker
                self.circuit_breaker_failures = 0
                
        return False
        
    def _record_circuit_breaker_failure(self) -> None:
        """Record a circuit breaker failure."""
        self.circuit_breaker_failures += 1
        self.circuit_breaker_last_failure = time.time()
        
        if self.circuit_breaker_failures >= self.circuit_breaker_threshold:
            logger.warning("Circuit breaker opened due to failures")


# Utility functions for creating common message types

def create_request_message(
    sender: str,
    recipient: str,
    message_type: str,
    payload: Dict[str, Any],
    correlation_id: Optional[str] = None,
    priority: MessagePriority = MessagePriority.NORMAL
) -> Message:
    """Create a request message."""
    return Message(
        id=str(uuid.uuid4()),
        sender=sender,
        recipient=recipient,
        message_type=message_type,
        payload=payload,
        timestamp=time.time(),
        correlation_id=correlation_id or str(uuid.uuid4()),
        priority=priority
    )


def create_response_message(
    request_message: Message,
    payload: Dict[str, Any],
    success: bool = True
) -> Message:
    """Create a response message for a request."""
    response_type = f"{request_message.message_type}_response"
    if not success:
        response_type = f"{request_message.message_type}_error"
        
    return Message(
        id=str(uuid.uuid4()),
        sender=request_message.recipient,
        recipient=request_message.sender,
        message_type=response_type,
        payload=payload,
        timestamp=time.time(),
        correlation_id=request_message.correlation_id,
        priority=request_message.priority
    )


def create_broadcast_message(
    sender: str,
    message_type: str,
    payload: Dict[str, Any],
    priority: MessagePriority = MessagePriority.NORMAL
) -> Message:
    """Create a broadcast message."""
    return Message(
        id=str(uuid.uuid4()),
        sender=sender,
        recipient="*",  # Broadcast indicator
        message_type=message_type,
        payload=payload,
        timestamp=time.time(),
        priority=priority
    )