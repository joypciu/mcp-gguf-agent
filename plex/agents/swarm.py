"""
Plex SwarmOrchestrator
======================
Adaptive parallel task dispatcher and result aggregator.

How it works
------------
1. Task arrives → PlannerAgent decomposes it into typed SubTasks
2. Each SubTask is scored against every idle agent's role affinity
3. Best-fit agent receives the task via the MessageBus
4. Agents run concurrently in background threads
5. Dependency tracking: SubTask B waits for SubTask A's result before dispatch
6. Timeout watchdog: if an agent stalls, the task is rerouted to the next best agent
7. Results are collected; SynthesizerAgent merges them into the final answer
8. All inter-agent communication (questions/answers/broadcasts) happens in parallel

Parallelism model
-----------------
- Cloud providers (OpenAI/Anthropic): true HTTP concurrency, no special setup
- llama-server with --parallel N: up to N concurrent generation slots on one GPU/CPU
  The server shares the KV cache prefix across slots → very efficient for tasks
  that share a system prompt / context.
- llama-cli fallback: inherently sequential; swarm degrades gracefully to sequential
  but still benefits from pre-fetched memory context and structured decomposition.

Novelty vs typical LLM pipelines
----------------------------------
- NOT chain-of-thought (one model, sequential)
- NOT simple MapReduce (fan-out, fan-in with no communication)
- Agents communicate while working: a coder mid-generation can ask the researcher
  for a specific API detail and receive it before finishing the prompt
- Adaptive rerouting: slow/stuck agents get their tasks taken over
- Confidence-gated review: only low-confidence outputs get peer-reviewed
- Emergent context sharing: broadcaster-absorbed facts appear in all agents' prompts
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from plex.agents import (
    AgentRole, BaseAgent, SharedScratchpad, SubTask, TaskType,
    affinity, make_agent,
)
from plex.bus import Message, MessageBus, MsgType
from plex.providers import BaseProvider

log = logging.getLogger("plex.swarm")

# How many concurrent slots to request from llama-server
DEFAULT_PARALLEL_SLOTS = 4


# ---------------------------------------------------------------------------
# Agent pool
# ---------------------------------------------------------------------------

class AgentPool:
    """
    Maintains a fixed set of agents (one per role by default) and tracks
    their busyness so the dispatcher can make routing decisions.
    """

    def __init__(self, agents: List[BaseAgent]):
        self._agents: Dict[str, BaseAgent] = {a.id: a for a in agents}
        self._busy:   Set[str]             = set()
        self._lock    = threading.Lock()

    def start_all(self):
        for a in self._agents.values():
            a.start()

    def stop_all(self):
        for a in self._agents.values():
            a.stop()

    def mark_busy(self, agent_id: str):
        with self._lock:
            self._busy.add(agent_id)

    def mark_idle(self, agent_id: str):
        with self._lock:
            self._busy.discard(agent_id)

    def best_for(self, task_type: TaskType, exclude: Optional[Set[str]] = None) -> Optional[BaseAgent]:
        """
        Return the idle agent with the highest affinity for task_type.
        If all agents with good affinity are busy, pick the least-busy good one.
        """
        exclude = exclude or set()
        with self._lock:
            busy = set(self._busy)

        scored: List[Tuple[float, bool, BaseAgent]] = []
        for agent in self._agents.values():
            if agent.id in exclude:
                continue
            score = affinity(agent.role, task_type)
            is_busy = agent.id in busy
            scored.append((score, is_busy, agent))

        if not scored:
            return None
        # Sort: highest affinity first, idle before busy
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[0][2]

    def all_agents(self) -> List[BaseAgent]:
        return list(self._agents.values())

    def get(self, agent_id: str) -> Optional[BaseAgent]:
        return self._agents.get(agent_id)


# ---------------------------------------------------------------------------
# Dependency graph
# ---------------------------------------------------------------------------

class DepGraph:
    """Tracks which subtasks must complete before others can start."""

    def __init__(self, subtasks: List[SubTask]):
        self._tasks: Dict[str, SubTask] = {t.id: t for t in subtasks}
        self._lock = threading.Lock()

    def ready(self) -> List[SubTask]:
        """Return all tasks whose dependencies are all satisfied."""
        with self._lock:
            done_ids = {t.id for t in self._tasks.values() if t.is_done}
            return [
                t for t in self._tasks.values()
                if not t.is_done and
                   t.assigned_to is None and
                   all(d in done_ids for d in t.depends_on)
            ]

    def mark_done(self, task_id: str):
        with self._lock:
            if task_id in self._tasks:
                pass  # is_done derives from task.result

    def all_done(self) -> bool:
        with self._lock:
            return all(t.is_done for t in self._tasks.values())

    def inject_context(self):
        """Propagate completed results as context into dependent tasks."""
        with self._lock:
            for task in self._tasks.values():
                if task.is_done or task.assigned_to is not None:
                    continue
                for dep_id in task.depends_on:
                    dep = self._tasks.get(dep_id)
                    if dep and dep.result:
                        task.context = (task.context + f"\n\n[Result from {dep_id}]:\n{dep.result[:800]}").strip()


# ---------------------------------------------------------------------------
# SwarmOrchestrator
# ---------------------------------------------------------------------------

class SwarmOrchestrator:
    """
    Coordinates a pool of specialised agents to solve tasks in parallel.

    Usage:
        swarm = SwarmOrchestrator.build(provider, memory=mem)
        result = swarm.run("Write a REST API with JWT auth in Python")
        print(result)
    """

    def __init__(
        self,
        pool: AgentPool,
        bus: MessageBus,
        scratchpad: SharedScratchpad,
        provider: BaseProvider,
        memory=None,
        max_parallel: int = DEFAULT_PARALLEL_SLOTS,
        result_timeout: float = 300.0,
        reroute_after: float = 90.0,
    ):
        self.pool            = pool
        self.bus             = bus
        self.scratchpad      = scratchpad
        self.provider        = provider
        self.memory          = memory
        self.max_parallel    = max_parallel
        self.result_timeout  = result_timeout
        self.reroute_after   = reroute_after
        self._results:  Dict[str, SubTask] = {}
        self._result_lock    = threading.Lock()
        self._result_event   = threading.Event()
        self._running        = False

        # Register orchestrator on the bus to receive RESULT messages
        bus.register("orchestrator")

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        provider: BaseProvider,
        memory=None,
        roles: Optional[List[AgentRole]] = None,
        parallel_slots: int = DEFAULT_PARALLEL_SLOTS,
        result_timeout: float = 300.0,
    ) -> "SwarmOrchestrator":
        """
        Create a full swarm with one agent per role.

        For llama-server: the server is expected to have been started with
        --parallel N where N >= len(roles).  This is handled by LlamaCppProvider
        when parallel_slots > 1.
        """
        if roles is None:
            roles = list(AgentRole)

        bus        = MessageBus()
        scratchpad = SharedScratchpad()

        agents = [make_agent(r, provider, bus, scratchpad, memory) for r in roles]
        pool   = AgentPool(agents)

        return cls(pool, bus, scratchpad, provider, memory,
                   max_parallel=parallel_slots,
                   result_timeout=result_timeout)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self, task: str, context: str = "") -> Dict[str, Any]:
        """
        Execute a task using the full agent swarm.
        Returns {"output": str, "subtasks": [...], "duration": float, "agents_used": [...]}
        """
        start = time.time()
        self._running = True
        self._results.clear()
        self._result_event.clear()

        log.info("Swarm starting: %s", task[:80])

        # 1. Start agents
        self.pool.start_all()

        # 2. Plan (synchronous — we need the plan before we can dispatch)
        planner = self.pool.best_for(TaskType.PLAN)
        if planner and isinstance(planner, _PlannerCapable):
            subtasks = planner.decompose(task, context)  # type: ignore[attr-defined]
        else:
            subtasks = self._rule_based_plan(task)

        log.info("Plan: %d subtasks — %s", len(subtasks),
                 [(st.type.value, st.description[:40]) for st in subtasks])

        if not subtasks:
            subtasks = [SubTask(type=TaskType.GENERIC, description=task, context=context)]

        # Inject shared context into all subtasks
        for st in subtasks:
            if not st.context and context:
                st.context = context

        # 3. Build dependency graph and dispatch
        dep_graph = DepGraph(subtasks)
        self._dispatch_loop(dep_graph, task, start)

        # 4. Collect and synthesize
        output = self._synthesize(task, subtasks)
        duration = time.time() - start

        if self.memory:
            self.memory.log_task(task, output[:400], duration, "swarm")

        self.pool.stop_all()
        self._running = False

        return {
            "output":       output,
            "subtasks":     [{"id": st.id, "type": st.type.value,
                               "description": st.description[:60],
                               "result": (st.result or "")[:100],
                               "confidence": st.confidence,
                               "elapsed": round(st.elapsed, 1)}
                             for st in subtasks],
            "duration":     round(duration, 2),
            "agents_used":  list({st.assigned_to for st in subtasks if st.assigned_to}),
        }

    # ------------------------------------------------------------------
    # Dispatch loop
    # ------------------------------------------------------------------

    def _dispatch_loop(self, dep_graph: DepGraph, original_task: str, start_time: float):
        """
        Continuously dispatch ready subtasks and collect results until all are done
        or the global timeout is hit.
        """
        dispatched: Set[str] = set()
        watchdog_thread = threading.Thread(target=self._watchdog, args=(dep_graph,),
                                           daemon=True, name="plex-watchdog")
        watchdog_thread.start()

        # Collector thread listens on orchestrator inbox
        collector = threading.Thread(target=self._collect_results, args=(dep_graph,),
                                     daemon=True, name="plex-collector")
        collector.start()

        deadline = start_time + self.result_timeout

        while not dep_graph.all_done() and time.time() < deadline:
            dep_graph.inject_context()
            ready = dep_graph.ready()

            for subtask in ready:
                if subtask.id in dispatched:
                    continue
                agent = self.pool.best_for(subtask.type)
                if agent is None:
                    # No agent available — assign to any running agent
                    agents = self.pool.all_agents()
                    agent = agents[0] if agents else None
                if agent is None:
                    log.error("No agents available for task %s", subtask.id)
                    subtask.error = "No agent available"
                    continue

                subtask.assigned_to = agent.id
                self.pool.mark_busy(agent.id)
                dispatched.add(subtask.id)
                log.info("Dispatch %s → %s [%s]", subtask.type.value, agent.id, subtask.id)
                self.bus.publish(Message.task("orchestrator", agent.id, subtask))

            time.sleep(0.05)

        # Signal collector to stop
        self.bus.publish(Message.control("orchestrator", "orchestrator", "STOP_COLLECT"))
        collector.join(timeout=5.0)
        self._stop_event_set = True

    def _collect_results(self, dep_graph: DepGraph):
        """Collect RESULT messages from the orchestrator inbox."""
        stop = False
        while not stop:
            msg = self.bus.get("orchestrator", timeout=0.1)
            if msg is None:
                continue
            if msg.type == MsgType.CONTROL and msg.content == "STOP_COLLECT":
                stop = True
                continue
            if msg.type == MsgType.RESULT:
                completed_task: SubTask = msg.content
                with self._result_lock:
                    self._results[completed_task.id] = completed_task
                self.pool.mark_idle(completed_task.assigned_to or "")
                log.debug("Collected result for task %s (conf=%.2f)",
                          completed_task.id, completed_task.confidence)

    def _watchdog(self, dep_graph: DepGraph):
        """Detect stalled agents and reroute their tasks."""
        while self._running:
            time.sleep(5.0)
            for subtask in dep_graph._tasks.values():
                if subtask.timed_out:
                    log.warning("Watchdog: task %s stalled on %s — rerouting",
                                subtask.id, subtask.assigned_to)
                    stalled_agent = subtask.assigned_to
                    # Reset assignment so dispatch loop picks it up again
                    subtask.assigned_to = None
                    subtask.started_at  = None
                    self.pool.mark_idle(stalled_agent or "")

    # ------------------------------------------------------------------
    # Rule-based planner (fallback for tiny models)
    # ------------------------------------------------------------------

    def _rule_based_plan(self, task: str) -> List[SubTask]:
        """
        Simple keyword-based decomposition — used when the planner LLM is too
        small/unreliable to produce a structured plan.
        """
        t = task.lower()
        subtasks: List[SubTask] = []

        if any(k in t for k in ["code", "function", "implement", "class", "write", "build",
                                  "algorithm", "script", "api", "rest", "app"]):
            subtasks.append(SubTask(type=TaskType.RESEARCH,
                                    description=f"Research context for: {task[:100]}",
                                    priority=1))
            subtasks.append(SubTask(type=TaskType.CODE,
                                    description=task,
                                    depends_on=[subtasks[0].id] if subtasks else [],
                                    priority=2))
            subtasks.append(SubTask(type=TaskType.REVIEW,
                                    description=f"Review the generated code",
                                    depends_on=[subtasks[-1].id],
                                    priority=3))
        elif any(k in t for k in ["search", "find", "explain", "what", "how", "why", "research"]):
            subtasks.append(SubTask(type=TaskType.RESEARCH, description=task, priority=1))
        else:
            subtasks.append(SubTask(type=TaskType.GENERIC, description=task, priority=1))

        return subtasks

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------

    def _synthesize(self, original_task: str, subtasks: List[SubTask]) -> str:
        """Merge agent outputs into a final answer."""
        parts: Dict[str, str] = {}
        for st in subtasks:
            if st.result:
                parts[f"{st.type.value}_{st.id}"] = st.result

        if not parts:
            return "(No results produced by agents)"

        # If only one result, return it directly
        if len(parts) == 1:
            return next(iter(parts.values()))

        # Use the SynthesizerAgent if available
        synth_agent = self.pool.best_for(TaskType.SYNTHESIZE)
        if synth_agent and hasattr(synth_agent, "synthesize"):
            return synth_agent.synthesize(original_task, parts)  # type: ignore[attr-defined]

        # Fallback: join best result (highest confidence)
        best = max(subtasks, key=lambda st: st.confidence)
        return best.result or "\n\n".join(parts.values())


# Marker interface so we can check at runtime
class _PlannerCapable:
    def decompose(self, task: str, context: str = "") -> List[SubTask]: ...


# Monkey-patch PlannerAgent to also inherit the marker
from plex.agents import PlannerAgent as _PA
_PA.__bases__ = (_PA.__bases__[0], _PlannerCapable)
