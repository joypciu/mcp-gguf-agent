"""
MCP Universal LLM Agent Server — Standalone HTTP API
======================================================
When the MCP SDK is not installed, this module exposes the same tools
via a simple HTTP/JSON API on a configurable port.

Usage:
    python standalone_server.py --config config.json --port 8080
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from backends import BackendFactory, GenerationConfig
from agents.orchestrator import ParallelAgentPool, SelfHealingEngine
from memory.sqlite_memory import SharedMemory
from tools.execution import BashTool, FileOpsTool, PythonTool
from tools.web_search import WebSearchTool, WebFetchTool

log = logging.getLogger("mcp.standalone")


def build_app(config: dict):
    """Build a simple HTTP handler using stdlib only."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    backend = BackendFactory.create(config.get("backend", {}))
    memory = SharedMemory(config.get("memory_db", "agent_memory.db"))
    work_dir = config.get("working_dir", ".")
    bash = BashTool(work_dir)
    python = PythonTool(work_dir)
    files = FileOpsTool(work_dir)
    web_search = WebSearchTool()
    web_fetch = WebFetchTool()
    healer = SelfHealingEngine(backend, memory)
    agent_pool = ParallelAgentPool(memory, max_workers=config.get("max_workers", 4))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            log.info(format, *args)

        def _send_json(self, status: int, data: dict):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))

        def do_POST(self):
            if self.path != "/v1/tools/call":
                self._send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length).decode("utf-8")
                req = json.loads(body)
            except Exception as e:
                self._send_json(400, {"error": f"Bad request: {e}"})
                return

            name = req.get("name")
            args = req.get("arguments", {})
            result = self._execute(name, args)
            self._send_json(200, result)

        def _execute(self, name: str, args: dict) -> dict:
            try:
                if name == "generate":
                    cfg = GenerationConfig(temperature=args.get("temperature", 0.4), max_tokens=args.get("max_tokens", 4096))
                    return {"output": backend.generate(args["prompt"], cfg)}
                if name == "chat":
                    cfg = GenerationConfig(temperature=args.get("temperature", 0.4))
                    return {"output": backend.chat(args["messages"], cfg)}
                if name == "web_search":
                    return {"results": web_search.search(args["query"], args.get("max_results", 5))}
                if name == "web_fetch":
                    return web_fetch.fetch(args["url"])
                if name == "bash":
                    return bash.run(args["command"], args.get("timeout", 60))
                if name == "python":
                    return python.run(args["code"], args.get("timeout", 30))
                if name == "read_file":
                    return files.read(args["path"])
                if name == "write_file":
                    return files.write(args["path"], args["content"])
                if name == "list_dir":
                    return files.list_dir(args.get("path", "."))
                if name == "heal_code":
                    result = healer.run_with_healing(args["task"])
                    return {
                        "status": result.status,
                        "output": result.output,
                        "error": result.error,
                        "iterations": result.iterations,
                        "duration": result.duration,
                    }
                if name == "health":
                    return backend.health()
                return {"error": f"Unknown tool: {name}"}
            except Exception as e:
                return {"error": str(e)}

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, backend.health())
            elif self.path == "/v1/tools":
                self._send_json(200, {
                    "tools": [
                        "generate", "chat", "web_search", "web_fetch",
                        "bash", "python", "read_file", "write_file", "list_dir",
                        "heal_code", "health",
                    ]
                })
            else:
                self._send_json(404, {"error": "Not found"})

    return HTTPServer(("127.0.0.1", config.get("port", 8080)), Handler)


def build_config_from_args(args) -> dict:
    config = {
        "backend": {
            "type": args.backend_type or os.getenv("MCP_BACKEND_TYPE", "llama.cpp"),
        },
        "memory_db": args.memory_db or "agent_memory.db",
        "working_dir": args.work_dir or ".",
        "max_workers": args.max_workers or 4,
        "port": args.port or 8080,
    }
    backend_type = config["backend"]["type"]
    if backend_type == "llama.cpp":
        config["backend"].update({
            "llama_bin": args.llama_bin or os.getenv("MCP_LLAMA_BIN", ""),
            "model_path": args.model_path or os.getenv("MCP_MODEL_PATH", ""),
            "ngl": int(args.ngl or os.getenv("MCP_NGL", 99)),
            "ctx": int(args.ctx or os.getenv("MCP_CTX", 8192)),
        })
    elif backend_type == "ollama":
        config["backend"].update({
            "model": args.model or os.getenv("MCP_MODEL", "llama3"),
            "base_url": args.base_url or os.getenv("MCP_BASE_URL", "http://localhost:11434"),
        })
    elif backend_type == "openai":
        config["backend"].update({
            "model": args.model or os.getenv("MCP_MODEL", "gpt-4o"),
            "api_key": args.api_key or os.getenv("MCP_API_KEY", ""),
            "base_url": args.base_url or os.getenv("MCP_BASE_URL", None),
        })
    return config


def main():
    parser = argparse.ArgumentParser(description="Standalone HTTP API for Universal LLM Agent")
    parser.add_argument("--backend-type", choices=["llama.cpp", "ollama", "openai"], default="llama.cpp")
    parser.add_argument("--llama-bin", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--work-dir", default=".")
    parser.add_argument("--memory-db", default="agent_memory.db")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--config", help="JSON config file")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = build_config_from_args(args)

    if config["backend"]["type"] == "llama.cpp":
        if not config["backend"].get("llama_bin") or not config["backend"].get("model_path"):
            print("ERROR: For llama.cpp backend, --llama-bin and --model-path are required.")
            sys.exit(1)

    print(f"Starting standalone HTTP API on http://127.0.0.1:{config.get('port', 8080)}")
    print(f"Backend: {config['backend']['type']}")

    app = build_app(config)
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")


if __name__ == "__main__":
    main()
