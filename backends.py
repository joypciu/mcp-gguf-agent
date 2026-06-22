"""
MCP Universal LLM Agent Server — Backends
=========================================
Abstract backend interface + concrete implementations.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import httpx

log = logging.getLogger("mcp.backends")


@dataclass
class GenerationConfig:
    temperature: float = 0.4
    max_tokens: int = 4096
    top_p: float = 1.0


class BaseBackend(ABC):
    name = "base"

    @abstractmethod
    def generate(self, prompt: str, cfg: GenerationConfig) -> str:
        pass

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], cfg: GenerationConfig) -> str:
        pass

    @abstractmethod
    def health(self) -> Dict[str, Any]:
        pass


class LlamaCppBackend(BaseBackend):
    name = "llama.cpp"

    def __init__(self, model_path: str, llama_bin: str, ngl: int = 99,
                 ctx: int = 8192, use_server: bool = True, server_port: int = 8082):
        self.model_path = str(Path(model_path).resolve())
        self.llama_bin = llama_bin
        self.ngl = ngl
        self.ctx = ctx
        self.use_server = use_server
        self.server_port = server_port
        self._proc: Optional[subprocess.Popen] = None
        if use_server:
            self._start_server()

    def _start_server(self):
        server_bin = str(Path(self.llama_bin).parent / "llama-server.exe")
        if not Path(server_bin).exists():
            server_bin = self.llama_bin.replace("llama-cli", "llama-server")
        cmd = [
            server_bin,
            "-m", self.model_path,
            "--port", str(self.server_port),
            "-ngl", str(self.ngl),
            "-c", str(self.ctx),
            "--log-disable",
        ]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                          creationflags=flags)
            # Wait for health endpoint
            for _ in range(60):
                import time
                time.sleep(1)
                if self._proc.poll() is not None:
                    break
                try:
                    r = httpx.get(f"http://127.0.0.1:{self.server_port}/health", timeout=2.0)
                    if r.status_code == 200:
                        log.info("llama-server ready on :%d", self.server_port)
                        return
                except Exception:
                    pass
        except Exception as e:
            log.error("Failed to start llama-server: %s", e)

    def _server_generate(self, prompt: str, cfg: GenerationConfig) -> str:
        url = f"http://127.0.0.1:{self.server_port}/completion"
        payload = {
            "prompt": prompt,
            "n_predict": cfg.max_tokens,
            "temperature": cfg.temperature,
            "stream": False,
            "cache_prompt": True,
        }
        r = httpx.post(url, json=payload, timeout=600.0)
        r.raise_for_status()
        return r.json().get("content", "")

    def _cli_generate(self, prompt: str, cfg: GenerationConfig) -> str:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8")
        tmp.write(prompt)
        tmp.close()
        try:
            cmd = [
                self.llama_bin, "-m", self.model_path,
                "-n", str(cfg.max_tokens),
                "-c", str(self.ctx),
                "--temp", str(cfg.temperature),
                "-f", tmp.name,
                "--no-display-prompt",
                "--log-disable",
                "-ngl", str(self.ngl),
            ]
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                                    creationflags=flags, encoding="utf-8", errors="replace")
            return result.stdout or result.stderr or ""
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass

    def generate(self, prompt: str, cfg: GenerationConfig) -> str:
        if self.use_server and self._proc and self._proc.poll() is None:
            try:
                return self._server_generate(prompt, cfg)
            except Exception as e:
                log.warning("Server generation failed (%s), falling back to CLI", e)
        return self._cli_generate(prompt, cfg)

    def chat(self, messages: List[Dict[str, str]], cfg: GenerationConfig) -> str:
        parts = []
        for m in messages:
            role = m.get("role", "user").capitalize()
            parts.append(f"{role}: {m.get('content', '')}")
        parts.append("Assistant:")
        prompt = "\n\n".join(parts)
        return self.generate(prompt, cfg)

    def health(self) -> Dict[str, Any]:
        status = {"provider": self.name, "model": Path(self.model_path).name}
        if self.use_server and self._proc:
            status["server_running"] = self._proc.poll() is None
            try:
                r = httpx.get(f"http://127.0.0.1:{self.server_port}/health", timeout=3.0)
                status["server_status"] = r.json()
                status["status"] = "ok"
            except Exception as e:
                status["status"] = "degraded"
                status["error"] = str(e)
        else:
            status["status"] = "cli_mode"
        return status


class OllamaBackend(BaseBackend):
    name = "ollama"

    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=300.0)

    def generate(self, prompt: str, cfg: GenerationConfig) -> str:
        r = self._client.post(f"{self.base_url}/api/generate", json={
            "model": self.model, "prompt": prompt, "stream": False,
            "options": {"temperature": cfg.temperature, "num_predict": cfg.max_tokens},
        })
        return r.json().get("response", "")

    def chat(self, messages: List[Dict[str, str]], cfg: GenerationConfig) -> str:
        r = self._client.post(f"{self.base_url}/api/chat", json={
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": cfg.temperature, "num_predict": cfg.max_tokens},
        })
        return r.json().get("message", {}).get("content", "")

    def health(self) -> Dict[str, Any]:
        try:
            r = self._client.get(f"{self.base_url}/api/tags")
            return {"status": "ok", "models": [m["name"] for m in r.json().get("models", [])]}
        except Exception as e:
            return {"status": "error", "error": str(e)}


class OpenAIBackend(BaseBackend):
    name = "openai"

    def __init__(self, model: str = "gpt-4o", api_key: str = "", base_url: Optional[str] = None):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")
        self.model = model
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url)

    def generate(self, prompt: str, cfg: GenerationConfig) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
        )
        return resp.choices[0].message.content or ""

    def chat(self, messages: List[Dict[str, str]], cfg: GenerationConfig) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages,
            max_tokens=cfg.max_tokens, temperature=cfg.temperature,
        )
        return resp.choices[0].message.content or ""

    def health(self) -> Dict[str, Any]:
        try:
            models = self.client.models.list()
            return {"status": "ok", "models": [m.id for m in models.data[:5]]}
        except Exception as e:
            return {"status": "error", "error": str(e)}


class BackendFactory:
    @staticmethod
    def create(cfg: Dict[str, Any]) -> BaseBackend:
        backend_type = cfg.get("type", "llama.cpp")
        if backend_type == "llama.cpp":
            return LlamaCppBackend(
                model_path=cfg["model_path"],
                llama_bin=cfg.get("llama_bin", "llama-cli"),
                ngl=cfg.get("ngl", 99),
                ctx=cfg.get("ctx", 8192),
            )
        if backend_type == "ollama":
            return OllamaBackend(
                model=cfg.get("model", "llama3"),
                base_url=cfg.get("base_url", "http://localhost:11434"),
            )
        if backend_type == "openai":
            return OpenAIBackend(
                model=cfg.get("model", "gpt-4o"),
                api_key=cfg.get("api_key", ""),
                base_url=cfg.get("base_url"),
            )
        raise ValueError(f"Unknown backend type: {backend_type}")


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
