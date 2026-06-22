"""
Plex - Typed message bus for inter-agent communication.
"""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class MsgType(Enum):
    TASK = "task"
    RESULT = "result"
    QUESTION = "question"
    ANSWER = "answer"
    HELP = "help"
    CONTROL = "control"


@dataclass(order=True)
class Message:
    priority: int = field(compare=True)
    sender: str = field(compare=False)
    recipient: str = field(compare=False)
    type: MsgType = field(compare=False)
    content: any = field(compare=False)

    @classmethod
    def task(cls, sender: str, recipient: str, content) -> "Message":
        return cls(priority=3, sender=sender, recipient=recipient, type=MsgType.TASK, content=content)

    @classmethod
    def result(cls, sender: str, recipient: str, content) -> "Message":
        return cls(priority=3, sender=sender, recipient=recipient, type=MsgType.RESULT, content=content)

    @classmethod
    def question(cls, sender: str, recipient: str, content: str) -> "Message":
        return cls(priority=2, sender=sender, recipient=recipient, type=MsgType.QUESTION, content=content)

    @classmethod
    def answer(cls, sender: str, recipient: str, content: str) -> "Message":
        return cls(priority=2, sender=sender, recipient=recipient, type=MsgType.ANSWER, content=content)

    @classmethod
    def help_msg(cls, sender: str, recipient: str, content: str) -> "Message":
        return cls(priority=1, sender=sender, recipient=recipient, type=MsgType.HELP, content=content)

    @classmethod
    def control(cls, sender: str, recipient: str, content: str) -> "Message":
        return cls(priority=4, sender=sender, recipient=recipient, type=MsgType.CONTROL, content=content)


class MessageBus:
    """Priority pub/sub message bus."""

    def __init__(self):
        self._queues: Dict[str, queue.PriorityQueue] = {}
        self._lock = threading.Lock()

    def register(self, agent_id: str):
        with self._lock:
            if agent_id not in self._queues:
                self._queues[agent_id] = queue.PriorityQueue()

    def publish(self, msg: Message):
        with self._lock:
            q = self._queues.get(msg.recipient)
            if q is None:
                q = queue.PriorityQueue()
                self._queues[msg.recipient] = q
            q.put(msg)

    def get(self, agent_id: str, timeout: float = 0.1) -> Optional[Message]:
        with self._lock:
            q = self._queues.get(agent_id)
            if q is None:
                return None
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            return None

    def broadcast(self, msg: Message, exclude: Optional[List[str]] = None):
        exclude = exclude or []
        with self._lock:
            for aid, q in self._queues.items():
                if aid not in exclude:
                    q.put(msg)
