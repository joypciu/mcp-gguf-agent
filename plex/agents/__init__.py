"""
Plex - Agent definitions and swarm orchestration primitives.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from plex.providers import BaseProvider
from plex.bus import MessageBus

log = logging.getLogger("plex.agents")


class AgentRole(Enum):
    PLANNER = "planner"
    CODER = "coder"
    REVIEWER = "reviewer"
    RESEARCHER = "researcher"
    CRITIC = "critic"
    SYNTHESIZER = "synthesizer"


class TaskType(Enum):
    PLAN = "plan"
    CODE = "code"
    REVIEW = "review"
    RESEARCH = "research"
    CRITIC = "critic"
    SYNTHESIZE = "synthesize"
    GENERIC = "generic"


@dataclass
class SubTask:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    type: TaskType = TaskType.GENERIC
    description: str = ""
    context: str = ""
    depends_on: List[str] = field(default_factory=list)
    assigned_to: Optional[str] = None
    result: Optional[str] = None
    error: Optional[str] = None
    confidence: float = 0.0
    started_at: Optional[float] = None
    elapsed: float = 0.0

    @property
    def is_done(self) -> bool:
        return self.result is not None or self.error is not None

    @property
    def timed_out(self) -> bool:
        if self.started_at is None:
            return False
        return (time.time() - self.started_at) > 120.0


class BaseAgent:
    """Base class for all swarm agents."""

    def __init__(self, agent_id: str, role: AgentRole, provider: BaseProvider,
                 bus: MessageBus, scratchpad: "SharedScratchpad", memory=None):
        self.id = agent_id
        self.role = role
        self.provider = provider
        self.bus = bus
        self.scratchpad = scratchpad
        self.memory = memory
        self._running = False

    def start(self):
        self._running = True

    def stop(self):
        self._running = False

    def run_task(self, subtask: SubTask) -> SubTask:
        """Execute a subtask. Override in subclasses."""
        subtask.started_at = time.time()
        prompt = self._build_prompt(subtask)
        try:
            result = self.provider.generate(prompt, max_tokens=2048, temperature=0.3)
            subtask.result = result
            subtask.confidence = 0.7
        except Exception as e:
            subtask.error = str(e)
        subtask.elapsed = time.time() - (subtask.started_at or time.time())
        return subtask

    def _build_prompt(self, subtask: SubTask) -> str:
        return f"[{self.role.value.upper()}] {subtask.description}\n\nContext:\n{subtask.context}"


class PlannerAgent(BaseAgent):
    """Decomposes tasks into subtasks."""

    def decompose(self, task: str, context: str = "") -> List[SubTask]:
        prompt = (
            "You are a task planner. Break the following task into 2-5 clear subtasks. "
            "Return ONLY a JSON list of objects with 'type' and 'description' fields.\n\n"
            f"Task: {task}\n"
        )
        if context:
            prompt += f"Context: {context}\n"
        prompt += "\nSubtasks (JSON):"

        raw = self.provider.generate(prompt, max_tokens=1024, temperature=0.2)
        return self._parse_plan(raw, task)

    def _parse_plan(self, raw: str, original_task: str) -> List[SubTask]:
        import json
        import re
        # Try to extract JSON array
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
                subtasks = []
                prev_id = None
                for item in data:
                    st = SubTask(
                        type=TaskType(item.get("type", "generic")),
                        description=item.get("description", ""),
                    )
                    if prev_id:
                        st.depends_on = [prev_id]
                    prev_id = st.id
                    subtasks.append(st)
                return subtasks
            except Exception:
                pass
        # Fallback: single generic task
        return [SubTask(type=TaskType.GENERIC, description=original_task)]


class CoderAgent(BaseAgent):
    """Generates code."""
    pass


class ReviewerAgent(BaseAgent):
    """Reviews code and returns confidence score."""

    def run_task(self, subtask: SubTask) -> SubTask:
        subtask.started_at = time.time()
        prompt = (
            f"Review this code/output and rate its quality 0.0-1.0. "
            f"Return ONLY a JSON object with 'score' and 'feedback'.\n\n"
            f"{subtask.context}\n\nCode:\n{subtask.description}"
        )
        try:
            raw = self.provider.generate(prompt, max_tokens=512, temperature=0.2)
            import json, re
            m = re.search(r'\{.*?\}', raw, re.DOTALL)
            if m:
                data = json.loads(m.group())
                subtask.confidence = float(data.get("score", 0.5))
                subtask.result = data.get("feedback", raw)
            else:
                subtask.result = raw
                subtask.confidence = 0.5
        except Exception as e:
            subtask.error = str(e)
        subtask.elapsed = time.time() - (subtask.started_at or time.time())
        return subtask


class ResearchAgent(BaseAgent):
    """Gathers context."""
    pass


class CriticAgent(BaseAgent):
    """Challenges assumptions."""
    pass


class SynthesizerAgent(BaseAgent):
    """Merges results."""

    def synthesize(self, original_task: str, parts: Dict[str, str]) -> str:
        prompt = (
            "You are a synthesizer. Merge the following partial results into a single coherent answer.\n\n"
            f"Original task: {original_task}\n\n"
        )
        for key, val in parts.items():
            prompt += f"--- {key} ---\n{val[:800]}\n\n"
        prompt += "Final Answer:"
        return self.provider.generate(prompt, max_tokens=4096, temperature=0.3)


# ---------------------------------------------------------------------------
# Shared scratchpad
# ---------------------------------------------------------------------------

class SharedScratchpad:
    """Thread-safe KV store for agents."""

    def __init__(self):
        self._data: Dict[str, Any] = {}
        self._lock = __import__("threading").Lock()

    def write(self, key: str, value: Any):
        with self._lock:
            self._data[key] = value

    def read(self, key: str, default=None):
        with self._lock:
            return self._data.get(key, default)

    def wait_for(self, key: str, timeout: float = 30.0) -> Any:
        import time
        deadline = time.time() + timeout
        while time.time() < deadline:
            val = self.read(key)
            if val is not None:
                return val
            time.sleep(0.1)
        return None


# ---------------------------------------------------------------------------
# Role affinity map
# ---------------------------------------------------------------------------

_ROLE_AFFINITY: Dict[AgentRole, Dict[TaskType, float]] = {
    AgentRole.PLANNER:     {TaskType.PLAN: 1.0, TaskType.GENERIC: 0.5},
    AgentRole.CODER:       {TaskType.CODE: 1.0, TaskType.GENERIC: 0.6},
    AgentRole.REVIEWER:    {TaskType.REVIEW: 1.0, TaskType.CODE: 0.5},
    AgentRole.RESEARCHER:  {TaskType.RESEARCH: 1.0, TaskType.PLAN: 0.4},
    AgentRole.CRITIC:      {TaskType.CRITIC: 1.0, TaskType.REVIEW: 0.6},
    AgentRole.SYNTHESIZER: {TaskType.SYNTHESIZE: 1.0, TaskType.GENERIC: 0.5},
}


def affinity(role: AgentRole, task_type: TaskType) -> float:
    return _ROLE_AFFINITY.get(role, {}).get(task_type, 0.1)


def make_agent(role: AgentRole, provider: BaseProvider, bus: MessageBus,
               scratchpad: SharedScratchpad, memory=None) -> BaseAgent:
    aid = f"{role.value}-{str(uuid.uuid4())[:6]}"
    if role == AgentRole.PLANNER:
        return PlannerAgent(aid, role, provider, bus, scratchpad, memory)
    if role == AgentRole.CODER:
        return CoderAgent(aid, role, provider, bus, scratchpad, memory)
    if role == AgentRole.REVIEWER:
        return ReviewerAgent(aid, role, provider, bus, scratchpad, memory)
    if role == AgentRole.RESEARCHER:
        return ResearchAgent(aid, role, provider, bus, scratchpad, memory)
    if role == AgentRole.CRITIC:
        return CriticAgent(aid, role, provider, bus, scratchpad, memory)
    if role == AgentRole.SYNTHESIZER:
        return SynthesizerAgent(aid, role, provider, bus, scratchpad, memory)
    return BaseAgent(aid, role, provider, bus, scratchpad, memory)
