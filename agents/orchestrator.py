"""
MCP Universal LLM Agent Server — Agent Orchestration
=====================================================
Parallel agent pool, self-healing engine, bidirectional refinement.
"""
from __future__ import annotations

import concurrent.futures
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backends import BaseBackend, GenerationConfig
from memory.sqlite_memory import SharedMemory

log = logging.getLogger("mcp.agents")


@dataclass
class TaskResult:
    agent_id: str
    status: str  # success | error | timeout
    output: str = ""
    error: str = ""
    iterations: int = 0
    duration: float = 0.0


class SelfHealingEngine:
    """Generate code with auto-test and fix loop."""

    def __init__(self, backend: BaseBackend, memory: Optional[SharedMemory] = None):
        self.backend = backend
        self.memory = memory

    def run_with_healing(self, task: str, max_iterations: int = 3) -> TaskResult:
        start = time.time()
        code = ""
        for i in range(max_iterations):
            prompt = (
                f"Write Python code for: {task}\n"
                f"Previous attempt errors (if any): {code}\n"
                f"Return ONLY the code inside ```python ... ``` blocks."
            )
            raw = self.backend.generate(prompt, GenerationConfig(temperature=0.2, max_tokens=2048))
            code = self._extract_code(raw)
            error = self._test_code(code)
            if not error:
                return TaskResult(
                    agent_id="healer",
                    status="success",
                    output=code,
                    iterations=i + 1,
                    duration=time.time() - start,
                )
            log.info("Healing iteration %d failed: %s", i + 1, error)
            code = error

        return TaskResult(
            agent_id="healer",
            status="error",
            output=code,
            error="Max healing iterations reached",
            iterations=max_iterations,
            duration=time.time() - start,
        )

    @staticmethod
    def _extract_code(raw: str) -> str:
        import re
        m = re.search(r'```python\n(.*?)\n```', raw, re.DOTALL)
        return m.group(1) if m else raw

    @staticmethod
    def _test_code(code: str) -> str:
        import subprocess, sys, tempfile, os
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8")
        tmp.write(code)
        tmp.close()
        try:
            result = subprocess.run([sys.executable, tmp.name], capture_output=True, text=True, timeout=10)
            return result.stderr if result.returncode != 0 else ""
        except Exception as e:
            return str(e)
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass


@dataclass
class SubAgent:
    agent_id: str
    backend: BaseBackend
    role: str = "worker"


class ParallelAgentPool:
    """Pool of sub-agents for parallel execution."""

    def __init__(self, memory: Optional[SharedMemory] = None, max_workers: int = 4):
        self.memory = memory
        self.max_workers = max_workers
        self._agents: Dict[str, SubAgent] = {}

    def spawn(self, agent_id: str, backend: BaseBackend, role: str = "worker") -> SubAgent:
        agent = SubAgent(agent_id=agent_id, backend=backend, role=role)
        self._agents[agent_id] = agent
        return agent

    def run_parallel(self, tasks: List[Dict[str, Any]]) -> List[TaskResult]:
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as exe:
            futures = {}
            for task in tasks:
                agent_id = task.get("agent_id", "default")
                agent = self._agents.get(agent_id)
                if agent is None:
                    results.append(TaskResult(agent_id=agent_id, status="error", error="Agent not found"))
                    continue
                future = exe.submit(self._run_single, agent, task.get("prompt", ""))
                futures[future] = agent_id

            for future in concurrent.futures.as_completed(futures):
                agent_id = futures[future]
                try:
                    results.append(future.result())
                except Exception as e:
                    results.append(TaskResult(agent_id=agent_id, status="error", error=str(e)))
        return results

    def run_bidirectional(self, task: str, agent_a_id: str, agent_b_id: str, rounds: int = 2) -> str:
        agent_a = self._agents.get(agent_a_id)
        agent_b = self._agents.get(agent_b_id)
        if not agent_a or not agent_b:
            return "Error: one or both agents not found"

        current = task
        for r in range(rounds):
            raw_a = agent_a.backend.generate(
                f"[Round {r+1}] Improve this solution:\n{current}",
                GenerationConfig(max_tokens=2048),
            )
            raw_b = agent_b.backend.generate(
                f"[Round {r+1}] Critique and refine:\n{raw_a}",
                GenerationConfig(max_tokens=2048),
            )
            current = raw_b
        return current

    def _run_single(self, agent: SubAgent, prompt: str) -> TaskResult:
        start = time.time()
        try:
            output = agent.backend.generate(prompt, GenerationConfig())
            return TaskResult(
                agent_id=agent.agent_id,
                status="success",
                output=output,
                duration=time.time() - start,
            )
        except Exception as e:
            return TaskResult(
                agent_id=agent.agent_id,
                status="error",
                error=str(e),
                duration=time.time() - start,
            )
