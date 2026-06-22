"""
Plex - Main Engine
==================
Orchestrates LLM providers with mode-based routing, context budgeting,
and small-model-aware prompt adaptation.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Generator, List, Optional

from plex.providers import BaseProvider, ModelProfile

log = logging.getLogger("plex.engine")


# ---------------------------------------------------------------------------
# Prompt templates — compact vs full
# ---------------------------------------------------------------------------

_CODE_PROMPT_FULL = """\
You are an expert programmer. Write complete, correct, production-ready Python code.
Include type hints and handle edge cases. After the code, add a brief explanation.

Task: {task}

Code:"""

_CODE_PROMPT_COMPACT = """\
Write correct Python code only. No explanations before the code.

Task: {task}

```python"""

_RESEARCH_PROMPT_FULL = """\
You are a research assistant. Answer comprehensively using the search results below.
Cite sources where possible.

Task: {task}

Search Results:
{search}

Answer:"""

_RESEARCH_PROMPT_COMPACT = """\
Answer briefly using these results.

Task: {task}
Results: {search}

Answer:"""

_PIPELINE_PLAN_FULL = """\
Break this task into clear numbered steps. Output ONLY the numbered list.

Task: {task}

Steps:"""

_PIPELINE_PLAN_COMPACT = """\
List steps for: {task}

Steps:"""

_PIPELINE_EXEC_FULL = """\
Execute this task step by step. Show your work.

Task: {task}
Plan:
{plan}

Output:"""

_PIPELINE_EXEC_COMPACT = """\
Do: {task}
Plan: {plan}
Output:"""


class PlexEngine:
    """
    Main entry point.

    Automatically adapts prompts and token budgets based on the provider's
    ModelProfile — tiny/small models get compact prompts so they stay within
    their limited context windows.
    """

    def __init__(self, provider: BaseProvider, config: Optional[Dict] = None):
        self.provider = provider
        self.config = config or {}
        self.history: List[Dict[str, Any]] = []
        self.skills = self._load_skills()
        self._profile: Optional[ModelProfile] = getattr(provider, "profile", None)
        log.info("PlexEngine ready — provider=%s profile=%s",
                 type(provider).__name__, self._profile)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, task: str, mode: str = "auto", **kwargs) -> Dict[str, Any]:
        """
        Execute a task.

        mode: auto | code | research | chat | pipeline | swarm
        """
        start = time.time()

        if mode == "swarm":
            return self._swarm_mode(task, **kwargs)

        if mode == "auto":
            mode = self._detect_mode(task)

        log.debug("execute mode=%s task=%r", mode, task[:80])

        if mode == "code":
            result = self._code_mode(task, **kwargs)
        elif mode == "research":
            result = self._research_mode(task, **kwargs)
        elif mode == "chat":
            result = self._chat_mode(task, **kwargs)
        elif mode == "pipeline":
            result = self._pipeline_mode(task, **kwargs)
        else:
            result = self._direct_generate(task, **kwargs)

        duration = time.time() - start
        self.history.append({"task": task, "mode": mode, "duration": duration})
        log.debug("done in %.1fs", duration)

        return {
            "output": result,
            "mode": mode,
            "duration": duration,
            "provider": type(self.provider).__name__,
        }

    def stream(self, task: str, **kwargs) -> Generator[str, None, None]:
        """Stream tokens from the provider."""
        yield from self.provider.stream(
            task,
            max_tokens=kwargs.get("max_tokens", 2048),
            temperature=kwargs.get("temperature", 0.7),
        )

    def health(self) -> Dict[str, Any]:
        return {
            "provider": self.provider.health(),
            "history_count": len(self.history),
            "profile": str(self._profile) if self._profile else None,
            "config": self.config,
        }

    # ------------------------------------------------------------------
    # Mode helpers
    # ------------------------------------------------------------------

    def _is_compact(self) -> bool:
        if self._profile:
            return self._profile.prompt_style() == "compact"
        return False

    def _detect_mode(self, task: str) -> str:
        t = task.lower()
        if any(k in t for k in ["code", "function", "implement", "script", "class",
                                  "def ", "algorithm", "snippet"]):
            return "code"
        if any(k in t for k in ["search", "find", "look up", "google", "research",
                                  "what is", "who is", "when did", "explain"]):
            return "research"
        if any(k in t for k in ["write", "create", "build", "design", "architecture",
                                  "plan", "outline"]):
            return "pipeline"
        return "chat"

    def _max_tokens(self, kwargs: Dict, default: int) -> int:
        # Respect explicit kwarg; otherwise scale down for tiny models
        explicit = kwargs.get("max_tokens")
        if explicit:
            return int(explicit)
        if self._profile and self._profile.is_tiny:
            return min(default, 1024)
        return default

    def _temperature(self, kwargs: Dict, default: float) -> float:
        return float(kwargs.get("temperature", default))

    def _code_mode(self, task: str, **kwargs) -> str:
        if self._is_compact():
            prompt = _CODE_PROMPT_COMPACT.format(task=task)
        else:
            prompt = _CODE_PROMPT_FULL.format(task=task)
        return self.provider.generate(
            prompt,
            max_tokens=self._max_tokens(kwargs, 4096),
            temperature=self._temperature(kwargs, 0.15),
            is_code=True,
        )

    def _research_mode(self, task: str, **kwargs) -> str:
        search_results = self._web_search_text(task)
        if self._is_compact():
            prompt = _RESEARCH_PROMPT_COMPACT.format(task=task, search=search_results[:500])
        else:
            prompt = _RESEARCH_PROMPT_FULL.format(task=task, search=search_results)
        return self.provider.generate(
            prompt,
            max_tokens=self._max_tokens(kwargs, 2048),
            temperature=self._temperature(kwargs, 0.4),
        )

    def _chat_mode(self, task: str, **kwargs) -> str:
        return self.provider.chat(
            [{"role": "user", "content": task}],
            max_tokens=self._max_tokens(kwargs, 2048),
            temperature=self._temperature(kwargs, 0.7),
        )

    def _pipeline_mode(self, task: str, **kwargs) -> str:
        compact = self._is_compact()
        plan_prompt = (_PIPELINE_PLAN_COMPACT if compact else _PIPELINE_PLAN_FULL).format(task=task)
        plan = self.provider.generate(plan_prompt, max_tokens=512, temperature=0.2)

        exec_prompt = (_PIPELINE_EXEC_COMPACT if compact else _PIPELINE_EXEC_FULL).format(
            task=task, plan=plan
        )
        return self.provider.generate(
            exec_prompt,
            max_tokens=self._max_tokens(kwargs, 4096),
            temperature=self._temperature(kwargs, 0.4),
        )

    def _direct_generate(self, task: str, **kwargs) -> str:
        return self.provider.generate(
            task,
            max_tokens=self._max_tokens(kwargs, 2048),
            temperature=self._temperature(kwargs, 0.7),
        )

    def _swarm_mode(self, task: str, **kwargs) -> Dict[str, Any]:
        """Run the full bi-directional parallel agent swarm."""
        from plex.agents.swarm import SwarmOrchestrator
        memory = kwargs.pop("memory", getattr(self, "_memory", None))
        parallel_slots = kwargs.pop("parallel_slots", 4)
        context = kwargs.pop("context", "")
        swarm = SwarmOrchestrator.build(
            provider=self.provider,
            memory=memory,
            parallel_slots=parallel_slots,
        )
        return swarm.run(task, context=context)

    def _web_search_text(self, query: str) -> str:
        try:
            from duckduckgo_search import DDGS
            q = query.replace("search", "").replace("find", "").replace("look up", "").strip()
            with DDGS() as ddgs:
                results = ddgs.text(q, max_results=5)
            return "\n".join(f"- {r['title']}: {r['body'][:200]}" for r in results)
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Built-in skills (callable from engine.skills dict)
    # ------------------------------------------------------------------

    def _load_skills(self) -> Dict[str, Any]:
        return {
            "web_search": self._web_search,
            "web_fetch": self._web_fetch,
            "file_read": self._file_read,
            "file_write": self._file_write,
            "python_exec": self._python_exec,
            "shell_exec": self._shell_exec,
        }

    def _web_search(self, query: str, max_results: int = 5) -> List[Dict]:
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results))
        except Exception as e:
            return [{"error": str(e)}]

    def _web_fetch(self, url: str) -> Dict[str, str]:
        try:
            import httpx
            from bs4 import BeautifulSoup
            r = httpx.get(url, follow_redirects=True, timeout=30)
            soup = BeautifulSoup(r.text, "html.parser")
            for tag in soup(["script", "style", "nav"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return {"title": soup.title.string if soup.title else "", "text": text[:15000]}
        except Exception as e:
            return {"error": str(e)}

    def _file_read(self, path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception as e:
            return f"Error: {e}"

    def _file_write(self, path: str, content: str) -> str:
        try:
            from pathlib import Path as P
            P(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Wrote {len(content)} chars to {path}"
        except Exception as e:
            return f"Error: {e}"

    def _python_exec(self, code: str, timeout: int = 30) -> Dict[str, Any]:
        import subprocess, sys, tempfile, os
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8")
        tmp.write(code)
        tmp.close()
        try:
            result = subprocess.run(
                [sys.executable, tmp.name],
                capture_output=True, text=True, timeout=timeout,
            )
            return {"stdout": result.stdout, "stderr": result.stderr,
                    "returncode": result.returncode}
        except Exception as e:
            return {"error": str(e)}
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass

    def _shell_exec(self, command: str, timeout: int = 60) -> Dict[str, Any]:
        import subprocess
        shell = ["powershell", "-NoProfile", "-Command"] if os.name == "nt" else ["bash", "-c"]
        try:
            result = subprocess.run(
                shell + [command], capture_output=True, text=True, timeout=timeout,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            return {"stdout": result.stdout, "stderr": result.stderr,
                    "returncode": result.returncode}
        except Exception as e:
            return {"error": str(e)}


import os  # noqa: E402
