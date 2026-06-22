"""
MCP Universal LLM Agent Server
==============================
Entry point. Exposes tools via MCP protocol.
Supports multiple backends, parallel agents, web search, self-healing.

Usage:
    python server.py --config config.json
    # Or with env vars
    MCP_BACKEND_TYPE=llama.cpp MCP_MODEL_PATH=P:\\model.gguf python server.py
"""

import argparse
import asyncio
import json
import os
import sys
import traceback
from pathlib import Path

from dotenv import load_dotenv

# Ensure our package is importable
sys.path.insert(0, str(Path(__file__).parent))

# MCP imports — gracefully handle missing SDK
mcp_available = False
try:
    from mcp.server import Server as MCPServer
    from mcp.server.stdio import stdio_server
    from mcp.types import TextContent, Tool
    mcp_available = True
except ImportError:
    MCPServer = None
    TextContent = None
    Tool = None

from backends import BackendFactory, BaseBackend, GenerationConfig
from agents.orchestrator import ParallelAgentPool, SelfHealingEngine, SubAgent, TaskResult
from memory.sqlite_memory import SharedMemory
from tools.execution import BashTool, FileOpsTool, PythonTool
from tools.web_search import SearxNGTool, WebFetchTool, WebSearchTool


load_dotenv()


class UniversalAgentServer:
    """MCP Server with multi-backend LLM, tools, and agent orchestration."""

    def __init__(self, config: dict):
        self.config = config
        self.memory = SharedMemory(config.get("memory_db", "agent_memory.db"))

        # Initialize primary backend
        backend_cfg = config.get("backend", {})
        self.backend = BackendFactory.create(backend_cfg)

        # Initialize tools
        work_dir = config.get("working_dir", ".")
        self.bash = BashTool(work_dir)
        self.python = PythonTool(work_dir)
        self.files = FileOpsTool(work_dir)
        self.web_search = WebSearchTool()
        self.web_fetch = WebFetchTool()
        self.searxng = None
        if config.get("searxng_url"):
            self.searxng = SearxNGTool(config["searxng_url"])

        # Agent orchestration
        self.healer = SelfHealingEngine(self.backend, self.memory)
        self.agent_pool = ParallelAgentPool(self.memory, max_workers=config.get("max_workers", 4))

        # MCP Server
        if not mcp_available:
            raise ImportError("mcp SDK not installed. Run: pip install mcp>=1.6.0")
        self.server = MCPServer("universal-llm-agent")
        self._register_handlers()

    def _register_handlers(self):
        @self.server.list_tools()
        async def list_tools() -> list[Tool]:
            return [
                Tool(name="generate", description="Generate text using the LLM backend",
                     inputSchema={"type": "object", "properties": {"prompt": {"type": "string"}, "temperature": {"type": "number", "default": 0.4}, "max_tokens": {"type": "integer", "default": 4096}}, "required": ["prompt"]}),
                Tool(name="chat", description="Chat with the LLM using message history",
                     inputSchema={"type": "object", "properties": {"messages": {"type": "array", "items": {"type": "object"}}, "temperature": {"type": "number", "default": 0.4}}, "required": ["messages"]}),
                Tool(name="web_search", description="Search the web using DuckDuckGo",
                     inputSchema={"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer", "default": 5}}, "required": ["query"]}),
                Tool(name="web_fetch", description="Fetch and extract text from a URL",
                     inputSchema={"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}),
                Tool(name="bash", description="Run a shell command (PowerShell)",
                     inputSchema={"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer", "default": 60}}, "required": ["command"]}),
                Tool(name="python", description="Execute Python code",
                     inputSchema={"type": "object", "properties": {"code": {"type": "string"}, "timeout": {"type": "integer", "default": 30}}, "required": ["code"]}),
                Tool(name="read_file", description="Read a file",
                     inputSchema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}),
                Tool(name="write_file", description="Write a file",
                     inputSchema={"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}),
                Tool(name="list_dir", description="List directory contents",
                     inputSchema={"type": "object", "properties": {"path": {"type": "string", "default": "."}}, "required": []}),
                Tool(name="heal_code", description="Generate code with self-healing (auto-test and fix)",
                     inputSchema={"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}),
                Tool(name="spawn_agent", description="Spawn a sub-agent for parallel task execution",
                     inputSchema={"type": "object", "properties": {"agent_id": {"type": "string"}, "backend_config": {"type": "object"}, "role": {"type": "string", "default": "worker"}}, "required": ["agent_id", "backend_config"]}),
                Tool(name="run_parallel", description="Run multiple tasks in parallel across agents",
                     inputSchema={"type": "object", "properties": {"tasks": {"type": "array", "items": {"type": "object"}}}, "required": ["tasks"]}),
                Tool(name="run_bidirectional", description="Two agents refine a solution together",
                     inputSchema={"type": "object", "properties": {"task": {"type": "string"}, "agent_a": {"type": "string"}, "agent_b": {"type": "string"}, "rounds": {"type": "integer", "default": 2}}, "required": ["task", "agent_a", "agent_b"]}),
                Tool(name="get_learnings", description="Retrieve learned insights from memory",
                     inputSchema={"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]}),
                Tool(name="health", description="Check backend health",
                     inputSchema={"type": "object", "properties": {}}),
            ]

        @self.server.call_tool()
        async def call_tool(name: str, arguments: dict) -> list[TextContent]:
            result = await self._execute_tool(name, arguments)
            return [TextContent(type="text", text=json.dumps(result, indent=2, ensure_ascii=False))]

    async def _execute_tool(self, name: str, args: dict) -> dict:
        try:
            if name == "generate":
                cfg = GenerationConfig(temperature=args.get("temperature", 0.4), max_tokens=args.get("max_tokens", 4096))
                text = self.backend.generate(args["prompt"], cfg)
                return {"output": text}

            elif name == "chat":
                cfg = GenerationConfig(temperature=args.get("temperature", 0.4))
                text = self.backend.chat(args["messages"], cfg)
                return {"output": text}

            elif name == "web_search":
                results = self.web_search.search(args["query"], args.get("max_results", 5))
                return {"results": results}

            elif name == "web_fetch":
                return self.web_fetch.fetch(args["url"])

            elif name == "bash":
                return self.bash.run(args["command"], args.get("timeout", 60))

            elif name == "python":
                return self.python.run(args["code"], args.get("timeout", 30))

            elif name == "read_file":
                return self.files.read(args["path"])

            elif name == "write_file":
                return self.files.write(args["path"], args["content"])

            elif name == "list_dir":
                return self.files.list_dir(args.get("path", "."))

            elif name == "heal_code":
                result = self.healer.run_with_healing(args["task"])
                return {
                    "status": result.status,
                    "output": result.output,
                    "error": result.error,
                    "iterations": result.iterations,
                    "duration": result.duration,
                }

            elif name == "spawn_agent":
                backend = BackendFactory.create(args["backend_config"])
                agent = self.agent_pool.spawn(args["agent_id"], backend, args.get("role", "worker"))
                return {"status": "spawned", "agent_id": args["agent_id"], "backend": backend.name}

            elif name == "run_parallel":
                results = self.agent_pool.run_parallel(args["tasks"])
                return {"results": [{"agent_id": r.agent_id, "status": r.status, "output": r.output, "error": r.error} for r in results]}

            elif name == "run_bidirectional":
                output = self.agent_pool.run_bidirectional(
                    args["task"], args["agent_a"], args["agent_b"], args.get("rounds", 2)
                )
                return {"output": output}

            elif name == "get_learnings":
                learnings = self.memory.retrieve_learnings(args["query"], limit=args.get("limit", 5))
                return {"learnings": learnings}

            elif name == "health":
                return self.backend.health()

            else:
                return {"error": f"Unknown tool: {name}"}
        except Exception as e:
            return {"error": str(e), "traceback": traceback.format_exc()}

    async def run(self):
        if not mcp_available:
            raise ImportError(
                "MCP SDK not installed.\n"
                "  Install: pip install mcp>=1.6.0\n"
                "  Or use standalone mode: python standalone_server.py"
            )
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(read_stream, write_stream, self.server.create_initialization_options())


def build_config_from_args(args) -> dict:
    """Build config dict from CLI args and env vars."""
    config = {
        "backend": {
            "type": args.backend_type or os.getenv("MCP_BACKEND_TYPE", "llama.cpp"),
        },
        "memory_db": args.memory_db or "agent_memory.db",
        "working_dir": args.work_dir or ".",
        "max_workers": args.max_workers or 4,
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

    if args.searxng_url or os.getenv("MCP_SEARXNG_URL"):
        config["searxng_url"] = args.searxng_url or os.getenv("MCP_SEARXNG_URL")

    return config


def main():
    parser = argparse.ArgumentParser(description="MCP Universal LLM Agent Server")
    parser.add_argument("--backend-type", choices=["llama.cpp", "ollama", "openai"], help="LLM backend type")
    parser.add_argument("--llama-bin", help="Path to llama-completion.exe")
    parser.add_argument("--model-path", help="Path to .gguf model")
    parser.add_argument("--model", help="Model name (for Ollama/OpenAI)")
    parser.add_argument("--base-url", help="Base URL (Ollama/OpenAI compatible)")
    parser.add_argument("--api-key", help="API key (OpenAI)")
    parser.add_argument("--ngl", type=int, help="GPU layers")
    parser.add_argument("--ctx", type=int, help="Context size")
    parser.add_argument("--work-dir", default=".", help="Working directory")
    parser.add_argument("--memory-db", default="agent_memory.db", help="Memory DB path")
    parser.add_argument("--max-workers", type=int, default=4, help="Max parallel agents")
    parser.add_argument("--searxng-url", help="SearxNG instance URL")
    parser.add_argument("--config", help="JSON config file path")
    args = parser.parse_args()

    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = build_config_from_args(args)

    # Validate
    if config["backend"]["type"] == "llama.cpp":
        if not config["backend"].get("llama_bin") or not config["backend"].get("model_path"):
            print("ERROR: For llama.cpp backend, --llama-bin and --model-path are required.")
            sys.exit(1)
    elif config["backend"]["type"] == "openai":
        if not config["backend"].get("api_key"):
            print("ERROR: For OpenAI backend, --api-key is required.")
            sys.exit(1)

    print(f"Starting MCP Universal LLM Agent Server")
    print(f"Backend: {config['backend']['type']}")
    print(f"Memory:  {config['memory_db']}")

    agent_server = UniversalAgentServer(config)
    asyncio.run(agent_server.run())


if __name__ == "__main__":
    main()
