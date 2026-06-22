"""
Plex - Universal LLM Provider Interface
========================================
Supports local and cloud LLMs. Optimised for small models (1B-3B) on
CPU-only machines (HDD / SSD) as well as GPU acceleration.

Provider names (case-insensitive, hyphens/underscores stripped):
  Local  : llama.cpp  llamacpp  ollama  lmstudio
  Cloud  : openai  anthropic  claude  google  gemini  mistral  cohere
  Meta   : fallback  (tries providers in order until one works)
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

log = logging.getLogger("plex.providers")


# ---------------------------------------------------------------------------
# Model Profile — auto-detect size / capability from filename
# ---------------------------------------------------------------------------

@dataclass
class ModelProfile:
    """Capabilities derived from a model filename / path."""
    name: str
    params_b: float          # billions of parameters (0 = unknown)
    is_tiny: bool            # < 2B
    is_small: bool           # 2B–4B
    ctx_limit: int           # safe context window
    optimal_threads: int     # CPU threads
    recommended_batch: int   # batch size (lower = slower but less RAM)
    use_mmap: bool           # memory-map weights (great for HDD/SSD)
    use_mlock: bool          # lock weights in RAM (good for SSD/RAM builds)
    quant: str               # e.g. Q4_K_M, Q8_0, F16
    has_thinking: bool       # model emits <think>…</think> blocks
    has_tools: bool          # model supports function calling

    @classmethod
    def from_path(cls, model_path: str) -> "ModelProfile":
        name = Path(model_path).stem.lower()

        # --- parameter count ---
        # Find ALL "NB" / "N.NB" tokens, take the largest that looks like a
        # model size (filters out e.g. "a1b" in "LFM2.5-8B-A1B")
        pb = 0.0
        candidates = re.findall(r'(?<![a-z])(\d+(?:\.\d+)?)\s*b(?![a-z0-9])', name)
        if candidates:
            # Filter: plausible model sizes are 0.5–200B
            sizes = [float(c) for c in candidates if 0.4 <= float(c) <= 200]
            if sizes:
                # Prefer the token that appears earliest in a "-NB-" / "_NB_" pattern
                # (i.e. "8b" in "lfm2.5-8b-a1b" rather than "1b")
                for m in re.finditer(r'[-_](\d+(?:\.\d+)?)b[-_]', name):
                    v = float(m.group(1))
                    if 0.4 <= v <= 200:
                        pb = v
                        break
                if pb == 0.0:
                    pb = max(sizes)  # fall back to largest candidate

        is_tiny = pb > 0 and pb < 2.5
        is_small = pb > 0 and pb < 4.5

        # --- context ---
        ctx = 2048 if is_tiny else (4096 if is_small else 8192)

        # --- CPU threads (leave 1-2 for OS) ---
        cpu_count = os.cpu_count() or 4
        threads = max(1, cpu_count - 1)

        # --- batch size (smaller = less peak RAM, better for HDD streaming) ---
        batch = 128 if is_tiny else (256 if is_small else 512)

        # --- quant ---
        quant = "unknown"
        for q in ["q2_k", "q3_k_m", "q4_0", "q4_k_m", "q5_k_m", "q6_k", "q8_0", "f16", "f32",
                  "iq2_xxs", "iq3_s", "iq4_nl"]:
            if q in name:
                quant = q.upper()
                break

        # --- special model traits ---
        has_thinking = any(k in name for k in ["qwq", "deepseek-r", "r1", "thinking", "reflect", "lfm"])
        has_tools = any(k in name for k in ["hermes", "functionary", "nexus", "tooluse", "tool"])

        return cls(
            name=Path(model_path).stem,
            params_b=pb,
            is_tiny=is_tiny,
            is_small=is_small,
            ctx_limit=ctx,
            optimal_threads=threads,
            recommended_batch=batch,
            use_mmap=True,          # always safe; OS page-cache handles it
            use_mlock=not is_tiny,  # lock if we have RAM to spare
            quant=quant,
            has_thinking=has_thinking,
            has_tools=has_tools,
        )

    def prompt_style(self) -> str:
        """Return 'compact' for tiny/small models, 'full' for larger ones."""
        return "compact" if (self.is_tiny or self.is_small) else "full"

    def __str__(self) -> str:
        size = f"{self.params_b}B" if self.params_b else "?B"
        flags = []
        if self.is_tiny:   flags.append("tiny")
        if self.is_small:  flags.append("small")
        if self.has_thinking: flags.append("thinking")
        if self.has_tools:    flags.append("tools")
        return f"ModelProfile({self.name}, {size}, ctx={self.ctx_limit}, threads={self.optimal_threads}, {self.quant}, [{','.join(flags)}])"


# ---------------------------------------------------------------------------
# Persistent llama-server manager
# ---------------------------------------------------------------------------

class _ServerInstance:
    """Manages a single llama-server process."""

    def __init__(self, model_path: str, port: int, ngl: int, ctx: int,
                 threads: int, batch: int, llama_bin: str,
                 use_mmap: bool = True, use_mlock: bool = False):
        self.model_path = model_path
        self.port = port
        self.ngl = ngl
        self.ctx = ctx
        self.threads = threads
        self.batch = batch
        self.llama_bin = llama_bin
        self.use_mmap = use_mmap
        self.use_mlock = use_mlock
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def _server_bin(self) -> str:
        return self.llama_bin.replace("llama-cli", "llama-server")

    def start(self, parallel_slots: int = 1) -> bool:
        with self._lock:
            if self._proc and self._proc.poll() is None:
                return True  # already running
            cmd = [
                self._server_bin(),
                "-m", self.model_path,
                "--port", str(self.port),
                "-ngl", str(self.ngl),
                "-c", str(self.ctx * max(1, parallel_slots)),  # total ctx = per-slot × slots
                "-t", str(self.threads),
                "-b", str(self.batch),
                "--log-disable",
            ]
            # --parallel N: multiple simultaneous generation slots (shared KV-cache prefix)
            if parallel_slots > 1:
                cmd.extend(["--parallel", str(parallel_slots)])
            if self.use_mmap:
                cmd.append("--mmap")
            if self.use_mlock:
                cmd.append("--mlock")
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            try:
                self._proc = subprocess.Popen(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=flags,
                )
            except FileNotFoundError:
                log.error("llama-server not found at %s", self._server_bin())
                return False

            # Poll until ready (up to 60 s for large models on HDD)
            url = f"http://127.0.0.1:{self.port}/health"
            import httpx
            for _ in range(60):
                time.sleep(1)
                if self._proc.poll() is not None:
                    log.error("llama-server exited early (check model path)")
                    return False
                try:
                    r = httpx.get(url, timeout=2.0)
                    if r.status_code == 200:
                        log.info("llama-server ready on :%d", self.port)
                        return True
                except Exception:
                    pass
            log.error("llama-server did not become ready within 60 s")
            return False

    def stop(self):
        with self._lock:
            if self._proc:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except Exception:
                    self._proc.kill()
                self._proc = None

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def ensure_running(self) -> bool:
        if not self.is_running():
            log.info("Restarting llama-server on :%d", self.port)
            return self.start()
        return True

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass


# Global registry: one server per (model_path, port)
_SERVER_REGISTRY: Dict[Tuple[str, int], _ServerInstance] = {}
_REGISTRY_LOCK = threading.Lock()


def get_or_start_server(model_path: str, port: int, ngl: int, ctx: int,
                        threads: int, batch: int, llama_bin: str,
                        use_mmap: bool = True, use_mlock: bool = False,
                        parallel_slots: int = 1) -> _ServerInstance:
    key = (str(Path(model_path).resolve()), port)
    with _REGISTRY_LOCK:
        if key not in _SERVER_REGISTRY:
            inst = _ServerInstance(model_path, port, ngl, ctx, threads, batch,
                                   llama_bin, use_mmap, use_mlock)
            inst.start(parallel_slots=parallel_slots)
            _SERVER_REGISTRY[key] = inst
        return _SERVER_REGISTRY[key]


# ---------------------------------------------------------------------------
# Base provider
# ---------------------------------------------------------------------------

class BaseProvider(ABC):
    """Abstract interface for any LLM provider."""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
                 stop: Optional[List[str]] = None, **kwargs) -> str:
        pass

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024,
             temperature: float = 0.7, **kwargs) -> str:
        pass

    @abstractmethod
    def stream(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
               **kwargs) -> Generator[str, None, None]:
        pass

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        pass

    @abstractmethod
    def get_context_length(self) -> int:
        pass

    # Optional: profile for local models
    @property
    def profile(self) -> Optional[ModelProfile]:
        return None


# ---------------------------------------------------------------------------
# Output cleaner (shared by CLI and server paths)
# ---------------------------------------------------------------------------

_THINKING_RE = [
    re.compile(r'\[Start thinking\].*?\[End thinking\]', re.DOTALL | re.IGNORECASE),
    re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE),
    re.compile(r'<\|thinking\|>.*?<\|/thinking\|>', re.DOTALL | re.IGNORECASE),
    re.compile(r'\[THINK\].*?\[/THINK\]', re.DOTALL | re.IGNORECASE),
]

_ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')

_BANNER_PREFIXES = {
    "build:", "model:", "modalities:", "available commands:", "sampling:",
    "generate:", "grammar:", "main:", "prompt:", "user:", "assistant:", "system:",
    "ggml_", "llama_", "warning:", "info:", "debug:", "error:", "[info]",
    "[warn]", "[error]", "[debug]",
}

_BANNER_CHARS = set("█▓▄▀│║┌┐└┘├┤┬┴┼─═╔╗╚╝╠╣╦╩╪")


def clean_llm_output(text: str, is_code: bool = False) -> str:
    """
    Aggressively clean LLM output.

    For code responses (is_code=True), handles the key failure mode where
    models that "think out loud" in plain prose (e.g. LFM2.5, Qwen-thinking)
    write English paragraphs BEFORE the actual code fence.  Everything before
    the first ``` is preamble and gets stripped.
    """
    if not text:
        return ""

    # 1. Remove tagged thinking/reasoning blocks
    for pat in _THINKING_RE:
        text = pat.sub("", text)

    # 2. Remove ANSI escape codes
    text = _ANSI_RE.sub("", text)

    # 3. Strip prose preamble for code responses.
    #    If any ``` fence exists, discard all text that comes before it.
    #    This handles "But wait... Thus we can write:\n```python" style output.
    if is_code and "```" in text:
        fence_idx = text.find("```")
        # Only strip if the preamble is actually prose (not already starting with code)
        preamble = text[:fence_idx]
        # Heuristic: if there's more than one sentence-ending . or ? before the fence,
        # it's definitely prose thinking — strip it.
        if preamble.count(".") > 1 or preamble.count("?") > 0 or len(preamble) > 120:
            text = text[fence_idx:]

    # 4. Remove Unicode box-drawing / llama.cpp banner lines
    lines = text.splitlines()
    cleaned: List[str] = []
    banner_done = False

    for line in lines:
        stripped = line.strip()

        if not banner_done:
            if not stripped:
                continue
            slow = stripped.lower()
            if any(slow.startswith(p) for p in _BANNER_PREFIXES):
                continue
            if stripped and stripped[0] in _BANNER_CHARS:
                continue
            if stripped in (">", ">>", ">>>", "assistant:", "user:"):
                continue
            banner_done = True

        if stripped.startswith(">") and len(stripped) <= 3:
            continue
        if stripped.lower() in ("exiting...", "/exit", "/clear", "/regen", "ctrl+c"):
            continue

        cleaned.append(line)

    text = "\n".join(cleaned)

    # 5. Remove trailing prompt artifacts
    text = re.sub(r'\n*>\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'Exiting\.\.\.[\s\x1b\[0m]*$', '', text)

    # 6. For code: strip common leading indentation (model sometimes indents whole response)
    if is_code:
        nonempty = [l for l in text.splitlines() if l.strip()]
        if nonempty:
            common = min(len(l) - len(l.lstrip()) for l in nonempty)
            if common > 0:
                text = "\n".join(
                    l[common:] if len(l) >= common else l
                    for l in text.splitlines()
                )

    return text.strip()


# ---------------------------------------------------------------------------
# LlamaCpp Provider (CLI + persistent server)
# ---------------------------------------------------------------------------

class LlamaCppProvider(BaseProvider):
    """
    Local llama.cpp via llama-server (persistent HTTP) or llama-cli fallback.

    CPU-first design:
      - Auto-tunes thread count, batch size, context from ModelProfile
      - --mmap  : models stream from HDD/SSD — huge files load instantly
      - --mlock : optionally pin weights in RAM for faster repeated inference
      - ngl=0   : pure CPU mode (set ngl=99 for full GPU offload)
    """

    def __init__(
        self,
        model_path: str,
        llama_bin: Optional[str] = None,
        ngl: int = 0,
        ctx: Optional[int] = None,
        threads: Optional[int] = None,
        batch: Optional[int] = None,
        use_server: bool = True,
        server_port: int = 8080,
        use_mmap: bool = True,
        use_mlock: bool = False,
        parallel_slots: int = 1,
    ):
        self.model_path = str(Path(model_path).resolve())
        self.llama_bin = llama_bin or "llama-cli"
        self.ngl = ngl
        self.use_server = use_server
        self.server_port = server_port

        # Auto-profile the model
        self._profile = ModelProfile.from_path(model_path)
        log.info("Model profile: %s", self._profile)

        self.ctx = ctx or self._profile.ctx_limit
        self.threads = threads or self._profile.optimal_threads
        self.batch = batch or self._profile.recommended_batch
        self.use_mmap = use_mmap
        self.use_mlock = use_mlock
        self._context_length = self.ctx

        self.parallel_slots = parallel_slots
        self._server: Optional[_ServerInstance] = None
        if use_server:
            self._server = get_or_start_server(
                self.model_path, server_port, ngl, self.ctx,
                self.threads, self.batch, self.llama_bin,
                use_mmap, use_mlock, parallel_slots,
            )

    @property
    def profile(self) -> Optional[ModelProfile]:
        return self._profile

    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
                 stop: Optional[List[str]] = None, **kwargs) -> str:
        is_code = kwargs.pop("is_code", False)
        # Retry server generation once on transient errors
        last_error = None
        for attempt in range(2):
            try:
                if self.use_server and self._server:
                    return self._generate_server(prompt, max_tokens, temperature, stop, is_code, **kwargs)
                return self._generate_cli(prompt, max_tokens, temperature, stop, is_code)
            except Exception as e:
                last_error = e
                if attempt == 0 and "connection" in str(e).lower():
                    log.warning("Transient error, retrying... (%s)", e)
                    import time
                    time.sleep(1.0)
                else:
                    break
        log.error("Generation failed: %s", last_error)
        return f"[ERROR: {last_error}]"


    def _generate_server(self, prompt: str, max_tokens: int, temperature: float,
                         stop: Optional[List[str]], is_code: bool = False, **kwargs) -> str:
        import httpx
        if not self._server or not self._server.ensure_running():
            log.warning("Server unavailable, falling back to CLI")
            return self._generate_cli(prompt, max_tokens, temperature, stop, is_code)

        url = f"http://127.0.0.1:{self.server_port}/completion"
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "stop": stop or [],
            "stream": False,
            "cache_prompt": True,    # prompt caching — speeds up repeated context
        }
        # Grammar constraint for code (forces model to output only a code block)
        grammar = kwargs.get("grammar")
        if grammar:
            payload["grammar"] = grammar

        try:
            r = httpx.post(url, json=payload, timeout=600.0)
            r.raise_for_status()
            raw = r.json().get("content", "")
            return clean_llm_output(raw, is_code=is_code)
        except Exception as e:
            log.warning("Server error (%s), falling back to CLI", e)
            return self._generate_cli(prompt, max_tokens, temperature, stop, is_code)

    def _generate_cli(self, prompt: str, max_tokens: int, temperature: float,
                      stop: Optional[List[str]], is_code: bool = False) -> str:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
        tmp.write(prompt)
        tmp.close()

        cmd = [
            self.llama_bin, "-m", self.model_path,
            "-n", str(max_tokens),
            "-c", str(self.ctx),
            "--temp", str(temperature),
            "-f", tmp.name,
            "--no-display-prompt",
            "--log-disable",
            "-t", str(self.threads),
            "-b", str(self.batch),
            "-ngl", str(self.ngl),
        ]
        if self.use_mmap:
            cmd.append("--mmap")

        for s in (stop or []):
            cmd.extend(["--stop", s])

        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600,
                creationflags=flags, encoding="utf-8", errors="replace",
            )
            output = result.stdout or result.stderr or ""
        except subprocess.TimeoutExpired:
            log.error("llama-cli timed out")
            output = ""
        except Exception as e:
            log.error("llama-cli error: %s", e)
            output = ""
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass

        return clean_llm_output(output, is_code=is_code)

    def stream(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
               **kwargs) -> Generator[str, None, None]:
        """Real token streaming from llama-server."""
        if not self.use_server or not self._server or not self._server.ensure_running():
            yield self.generate(prompt, max_tokens, temperature)
            return

        import httpx
        url = f"http://127.0.0.1:{self.server_port}/completion"
        payload = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "stream": True,
            "cache_prompt": True,
        }
        try:
            with httpx.stream("POST", url, json=payload, timeout=600.0) as r:
                for line in r.iter_lines():
                    if line.startswith("data: "):
                        try:
                            chunk = json.loads(line[6:])
                            token = chunk.get("content", "")
                            if token:
                                yield token
                            if chunk.get("stop"):
                                break
                        except Exception:
                            pass
        except Exception as e:
            log.warning("Streaming error: %s", e)

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024,
             temperature: float = 0.7, **kwargs) -> str:
        prompt = _messages_to_prompt(messages, self._profile)
        return self.generate(prompt, max_tokens, temperature)

    def health(self) -> Dict[str, Any]:
        status: Dict[str, Any] = {
            "provider": "llama.cpp",
            "model": self._profile.name,
            "profile": str(self._profile),
            "server_running": self._server.is_running() if self._server else False,
        }
        if self._server and self._server.is_running():
            try:
                import httpx
                r = httpx.get(f"http://127.0.0.1:{self.server_port}/health", timeout=3.0)
                status["server_status"] = r.json()
                status["status"] = "ok"
            except Exception as e:
                status["status"] = "degraded"
                status["error"] = str(e)
        else:
            status["status"] = "no_server"
        return status

    def get_context_length(self) -> int:
        return self._context_length

    def stop_server(self):
        if self._server:
            self._server.stop()


def _messages_to_prompt(messages: List[Dict[str, str]], profile: Optional[ModelProfile] = None) -> str:
    """Convert chat messages to a plain-text prompt suitable for llama.cpp."""
    parts = []
    for m in messages:
        role = m.get("role", "user").capitalize()
        content = m.get("content", "")
        parts.append(f"{role}: {content}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# OpenAI Provider
# ---------------------------------------------------------------------------

class OpenAIProvider(BaseProvider):
    """OpenAI, Azure OpenAI, or any OpenAI-compatible API (LM Studio, vLLM…)."""

    def __init__(self, model: str = "gpt-4o", api_key: Optional[str] = None,
                 base_url: Optional[str] = None, organization: Optional[str] = None):
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url,
            organization=organization,
        )
        self._context_length = 128000 if "gpt-4" in model else 16384

    _VALID_KWARGS = frozenset({
        "max_tokens", "temperature", "top_p", "frequency_penalty",
        "presence_penalty", "stop", "stream", "n", "logprobs",
        "top_logprobs", "response_format", "seed", "tools",
        "tool_choice", "user", "timeout",
    })

    def _clean_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in kwargs.items() if k in self._VALID_KWARGS}

    def _legacy_completion(self, prompt: str, max_tokens: int, temperature: float,
                            stop: Optional[List[str]] = None) -> str:
        resp = self.client.completions.create(
            model=self.model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop,
        )
        return resp.choices[0].text or ""

    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
                 stop: Optional[List[str]] = None, **kwargs) -> str:
        kwargs = self._clean_kwargs(kwargs)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=temperature,
            stop=stop, **kwargs,
        )
        text = resp.choices[0].message.content or ""
        # Some local models (e.g. Qwopus/Qwen3.5) return empty chat content;
        # fallback to the legacy /v1/completions endpoint.
        if not text.strip():
            try:
                text = self._legacy_completion(prompt, max_tokens, temperature, stop)
            except Exception:
                pass
        return text

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024,
             temperature: float = 0.7, **kwargs) -> str:
        kwargs = self._clean_kwargs(kwargs)
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages,
            max_tokens=max_tokens, temperature=temperature, **kwargs,
        )
        text = resp.choices[0].message.content or ""
        if not text.strip():
            try:
                prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
                text = self._legacy_completion(prompt, max_tokens, temperature)
            except Exception:
                pass
        return text

    def stream(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
               **kwargs) -> Generator[str, None, None]:
        kwargs = self._clean_kwargs(kwargs)
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=temperature, stream=True,
            **kwargs,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def health(self) -> Dict[str, Any]:
        try:
            models = self.client.models.list()
            return {"status": "ok", "models": [m.id for m in models.data[:5]]}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def get_context_length(self) -> int:
        return self._context_length


# ---------------------------------------------------------------------------
# Anthropic Provider
# ---------------------------------------------------------------------------

class AnthropicProvider(BaseProvider):
    """Anthropic Claude."""

    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None):
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        except ImportError:
            raise ImportError("pip install anthropic")
        self.model = model
        self._context_length = 200000

    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
                 stop: Optional[List[str]] = None, **kwargs) -> str:
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text if resp.content else ""

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024,
             temperature: float = 0.7, **kwargs) -> str:
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, temperature=temperature,
            messages=messages,
        )
        return resp.content[0].text if resp.content else ""

    def stream(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
               **kwargs) -> Generator[str, None, None]:
        with self.client.messages.stream(
            model=self.model, max_tokens=max_tokens, temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        ) as s:
            for text in s.text_stream:
                yield text

    def health(self) -> Dict[str, Any]:
        try:
            self.client.messages.create(
                model=self.model, max_tokens=1,
                messages=[{"role": "user", "content": "hi"}],
            )
            return {"status": "ok"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def get_context_length(self) -> int:
        return self._context_length


# ---------------------------------------------------------------------------
# Google Gemini Provider
# ---------------------------------------------------------------------------

class GoogleProvider(BaseProvider):
    """Google Gemini."""

    def __init__(self, model: str = "gemini-1.5-pro", api_key: Optional[str] = None):
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key or os.getenv("GOOGLE_API_KEY"))
            self._model = genai.GenerativeModel(model)
            self._context_length = 1_000_000
        except ImportError:
            raise ImportError("pip install google-generativeai")

    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
                 stop: Optional[List[str]] = None, **kwargs) -> str:
        resp = self._model.generate_content(
            prompt, generation_config={"max_output_tokens": max_tokens, "temperature": temperature},
        )
        return resp.text or ""

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024,
             temperature: float = 0.7, **kwargs) -> str:
        history = [{"role": m["role"], "parts": [m["content"]]} for m in messages[:-1]]
        chat = self._model.start_chat(history=history)
        resp = chat.send_message(
            messages[-1]["content"],
            generation_config={"max_output_tokens": max_tokens, "temperature": temperature},
        )
        return resp.text or ""

    def stream(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
               **kwargs) -> Generator[str, None, None]:
        for chunk in self._model.generate_content(
            prompt, stream=True,
            generation_config={"max_output_tokens": max_tokens, "temperature": temperature},
        ):
            yield chunk.text or ""

    def health(self) -> Dict[str, Any]:
        try:
            self._model.generate_content("hi", generation_config={"max_output_tokens": 1})
            return {"status": "ok"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def get_context_length(self) -> int:
        return self._context_length


# ---------------------------------------------------------------------------
# Ollama Provider
# ---------------------------------------------------------------------------

class OllamaProvider(BaseProvider):
    """Ollama local server."""

    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        import httpx
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=300.0)
        self._context_length = 8192

    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
                 stop: Optional[List[str]] = None, **kwargs) -> str:
        r = self._client.post(f"{self.base_url}/api/generate", json={
            "model": self.model, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        })
        return r.json().get("response", "")

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024,
             temperature: float = 0.7, **kwargs) -> str:
        r = self._client.post(f"{self.base_url}/api/chat", json={
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        })
        return r.json().get("message", {}).get("content", "")

    def stream(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
               **kwargs) -> Generator[str, None, None]:
        with self._client.stream("POST", f"{self.base_url}/api/generate",
                                 json={"model": self.model, "prompt": prompt, "stream": True,
                                       "options": {"temperature": temperature}}) as r:
            for line in r.iter_lines():
                if line:
                    try:
                        data = json.loads(line)
                        yield data.get("response", "")
                    except Exception:
                        pass

    def health(self) -> Dict[str, Any]:
        try:
            r = self._client.get(f"{self.base_url}/api/tags")
            return {"status": "ok", "models": [m["name"] for m in r.json().get("models", [])]}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def get_context_length(self) -> int:
        return self._context_length


# ---------------------------------------------------------------------------
# Fallback Chain Provider
# ---------------------------------------------------------------------------

class FallbackProvider(BaseProvider):
    """
    Tries each provider in order and returns the first successful response.
    Useful for resilient pipelines: try local GPU → local CPU → cloud API.
    """

    def __init__(self, providers: List[BaseProvider]):
        if not providers:
            raise ValueError("FallbackProvider needs at least one provider")
        self._providers = providers

    def _try_all(self, method: str, *args, **kwargs) -> str:
        last_err = ""
        for p in self._providers:
            try:
                result = getattr(p, method)(*args, **kwargs)
                if result:
                    return result
            except Exception as e:
                last_err = str(e)
                log.warning("Provider %s failed (%s), trying next", type(p).__name__, e)
        log.error("All providers failed. Last error: %s", last_err)
        return ""

    def generate(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
                 stop: Optional[List[str]] = None, **kwargs) -> str:
        return self._try_all("generate", prompt, max_tokens, temperature, stop, **kwargs)

    def chat(self, messages: List[Dict[str, str]], max_tokens: int = 1024,
             temperature: float = 0.7, **kwargs) -> str:
        return self._try_all("chat", messages, max_tokens, temperature, **kwargs)

    def stream(self, prompt: str, max_tokens: int = 1024, temperature: float = 0.7,
               **kwargs) -> Generator[str, None, None]:
        for p in self._providers:
            try:
                chunks = list(p.stream(prompt, max_tokens, temperature, **kwargs))
                if chunks:
                    yield from chunks
                    return
            except Exception as e:
                log.warning("Stream provider %s failed: %s", type(p).__name__, e)
        yield ""

    def health(self) -> Dict[str, Any]:
        return {f"provider_{i}": p.health() for i, p in enumerate(self._providers)}

    def get_context_length(self) -> int:
        return max(p.get_context_length() for p in self._providers)


# ---------------------------------------------------------------------------
# Provider Factory
# ---------------------------------------------------------------------------

PROVIDER_MAP: Dict[str, Any] = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "claude": AnthropicProvider,
    "llama.cpp": LlamaCppProvider,
    "llamacpp": LlamaCppProvider,
    "llama": LlamaCppProvider,
    "ollama": OllamaProvider,
    "google": GoogleProvider,
    "gemini": GoogleProvider,
    "fallback": FallbackProvider,
}


def create_provider(provider_type: str, **kwargs) -> BaseProvider:
    key = provider_type.lower().replace("-", "").replace("_", "").replace(".", "")
    # Also try with dots preserved for "llama.cpp"
    if key not in PROVIDER_MAP:
        key = provider_type.lower()
    if key not in PROVIDER_MAP:
        raise ValueError(f"Unknown provider '{provider_type}'. Available: {list(PROVIDER_MAP)}")
    return PROVIDER_MAP[key](**kwargs)


def list_providers() -> List[str]:
    return list(PROVIDER_MAP.keys())


def get_provider_config_schema(provider_type: str) -> Dict[str, Any]:
    schemas = {
        "openai":     {"model": "gpt-4o", "api_key": "string", "base_url": "string (optional)"},
        "anthropic":  {"model": "claude-sonnet-4-6", "api_key": "string"},
        "llama.cpp":  {"model_path": "string", "llama_bin": "string", "ngl": 0, "ctx": 4096,
                       "use_server": True, "server_port": 8080},
        "ollama":     {"model": "llama3", "base_url": "http://localhost:11434"},
        "google":     {"model": "gemini-1.5-pro", "api_key": "string"},
    }
    return schemas.get(provider_type.lower(), {})
