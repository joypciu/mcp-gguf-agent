#!/usr/bin/env python3
"""
Plex — Terminal UI (TUI)
========================
Rich interactive terminal interface for Plex.

Usage:
    python -m plex.cli.tui
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# ── Simple TUI without external deps ───────────────────────────────────────
class TUI:
    def __init__(self):
        self.width = 70
        self.history = []
        self.running = True

    def clear(self):
        os.system("cls" if os.name == "nt" else "clear")

    def header(self, title: str):
        print(f"\n{'=' * self.width}")
        print(f"  {title}")
        print(f"{'=' * self.width}")

    def box(self, title: str, content: list[str]):
        w = self.width - 4
        print(f"┌{'─' * w}┐")
        print(f"│ {title:<{w-1}}│")
        print(f"├{'─' * w}┤")
        for line in content:
            print(f"│ {line:<{w-1}}│")
        print(f"└{'─' * w}┘")

    def prompt(self) -> str:
        try:
            return input("\nplex> ").strip()
        except (EOFError, KeyboardInterrupt):
            self.running = False
            return "exit"

    def show_help(self):
        self.box("Commands", [
            "generate <prompt>     Generate text",
            "chat <message>        Chat mode",
            "health                Check provider health",
            "profile               Show model profile",
            "providers             List available providers",
            "memory <query>        Search memory",
            "clear                 Clear screen",
            "help                  Show this help",
            "exit                  Quit",
        ])

    def run_generate(self, text: str, provider_type: str = "llama.cpp"):
        from plex.providers import create_provider
        from plex.core.engine import PlexEngine

        print("Thinking...", end="", flush=True)
        try:
            pkwargs = {}
            if provider_type in ("llama.cpp", "llamacpp"):
                model = os.environ.get("MCP_MODEL_PATH", "")
                if not model:
                    # Auto-discover
                    from shared_registry import ModelRegistry
                    reg = ModelRegistry()
                    entry = reg.list_active()
                    if entry:
                        model = entry[0].model_path
                        pkwargs = {
                            "model_path": model,
                            "llama_bin": str(Path("P:/llama cpp/llama-b9534-bin-win-cuda-13.3-x64/llama-cli.exe")),
                            "ngl": 99,
                            "use_server": True,
                        }
                    else:
                        print("\nNo model found. Set MCP_MODEL_PATH or start llama-server.")
                        return
            provider = create_provider(provider_type, **pkwargs)
            engine = PlexEngine(provider)
            result = engine.execute(text, max_tokens=512)
            print(f"\r{' ' * 20}\r", end="")
            print(f"\n{'─' * self.width}")
            print(result["output"])
            print(f"{'─' * self.width}")
            print(f"[{result['duration']:.1f}s via {result['provider']}]")
        except Exception as e:
            print(f"\nError: {e}")

    def run_health(self, provider_type: str = "llama.cpp"):
        from plex.providers import create_provider
        try:
            pkwargs = {}
            if provider_type in ("llama.cpp", "llamacpp"):
                pkwargs = {
                    "model_path": os.environ.get("MCP_MODEL_PATH", "model.gguf"),
                    "llama_bin": str(Path("P:/llama cpp/llama-b9534-bin-win-cuda-13.3-x64/llama-cli.exe")),
                }
            provider = create_provider(provider_type, **pkwargs)
            health = provider.health()
            self.box("Health", [f"{k}: {v}" for k, v in health.items()])
        except Exception as e:
            print(f"Health check failed: {e}")

    def run(self):
        self.clear()
        self.header("Plex — Universal LLM Agent  v3.1")
        print("Type 'help' for commands, 'exit' to quit.\n")

        while self.running:
            user_input = self.prompt()
            if not user_input:
                continue

            parts = user_input.split(None, 1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd == "exit":
                print("Goodbye!")
                break
            elif cmd == "help":
                self.show_help()
            elif cmd == "clear":
                self.clear()
            elif cmd == "generate" or cmd == "gen":
                if arg:
                    self.run_generate(arg)
                else:
                    print("Usage: generate <prompt>")
            elif cmd == "chat":
                if arg:
                    self.run_generate(arg, provider_type="openai")
                else:
                    print("Usage: chat <message>")
            elif cmd == "health":
                self.run_health()
            elif cmd == "providers":
                from plex.providers import list_providers
                self.box("Providers", list_providers())
            else:
                # Default: treat as generate
                self.run_generate(user_input)


def main():
    tui = TUI()
    tui.run()


if __name__ == "__main__":
    main()
