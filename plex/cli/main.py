#!/usr/bin/env python3
"""
Plex CLI
========
Usage:
  plex --provider llama.cpp --model-path model.gguf --prompt "Write a sort function"
  plex --provider openai --model gpt-4o --prompt "Explain transformers"
  plex --provider ollama --model llama3 --mode code --prompt "Binary search"
  plex --config config.json --interactive
  python -m plex --help
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Allow running as `python plex/cli/main.py` from repo root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from plex.core.engine import PlexEngine
from plex.core.logging import setup_logging
from plex.providers import create_provider, list_providers


def main():
    parser = argparse.ArgumentParser(
        description="Plex — Universal LLM Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Local CPU model (1B-2B, works on any machine)
  plex --provider llama.cpp --model-path ~/models/qwen2.5-1.5b-q4_k_m.gguf --prompt "Hello"

  # Local GPU model (full offload)
  plex --provider llama.cpp --model-path model.gguf --ngl 99 --prompt "Write a REST API"

  # Cloud
  plex --provider anthropic --model claude-sonnet-4-6 --prompt "Review this code"

  # Fallback: try local first, fall back to OpenAI
  plex --provider openai --model gpt-4o-mini --prompt "task"

  # Interactive
  plex --config plex/configs/llamacpp-cuda.json --interactive
        """,
    )

    # Provider
    parser.add_argument("--provider", default=os.getenv("PLEX_PROVIDER", "openai"))
    parser.add_argument("--model", default=os.getenv("PLEX_MODEL", "gpt-4o"))
    parser.add_argument("--model-path", help="Path to .gguf model file")
    parser.add_argument("--llama-bin", default="llama-cli", help="Path to llama-cli executable")
    parser.add_argument("--api-key")
    parser.add_argument("--base-url")

    # Generation
    parser.add_argument("--prompt")
    parser.add_argument("--mode", default="auto",
                        choices=["auto", "code", "research", "chat", "pipeline", "swarm"])
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--stream", action="store_true")

    # Local model tuning
    parser.add_argument("--ctx", type=int, default=None,
                        help="Context window (auto-detected from model if omitted)")
    parser.add_argument("--ngl", type=int, default=0,
                        help="GPU layers: 0=CPU-only, 99=full GPU offload")
    parser.add_argument("--threads", type=int, default=None,
                        help="CPU threads (auto-detected if omitted)")
    parser.add_argument("--no-mmap", action="store_true",
                        help="Disable memory-mapping (mmap enabled by default — great for HDD/SSD)")
    parser.add_argument("--server-port", type=int, default=8080)
    parser.add_argument("--no-server", action="store_true",
                        help="Use llama-cli instead of llama-server (slower)")
    parser.add_argument("--parallel-slots", type=int, default=4,
                        help="llama-server parallel generation slots for swarm mode (default 4)")

    # Memory
    parser.add_argument("--memory-db", default=None,
                        help="Path to memory DB (default: plex_memory.db in project dir)")
    parser.add_argument("--no-memory", action="store_true")

    # Config / misc
    parser.add_argument("--config", help="Load settings from JSON file")
    parser.add_argument("--save-config")
    parser.add_argument("--interactive", "-i", action="store_true")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--profile", action="store_true",
                        help="Show model profile and exit")

    args = parser.parse_args()
    setup_logging(args.log_level)
    log = logging.getLogger("plex.cli")

    # Load config file
    config: dict = {}
    if args.config:
        with open(args.config) as f:
            config = json.load(f)

    # Build provider kwargs
    provider_type = (config.get("provider") or args.provider).lower()
    env_map = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
               "claude": "ANTHROPIC_API_KEY", "google": "GOOGLE_API_KEY", "gemini": "GOOGLE_API_KEY"}

    pkwargs: dict = {}
    if provider_type in env_map:
        pkwargs["api_key"] = args.api_key or os.getenv(env_map[provider_type])
        pkwargs["model"] = args.model
    if provider_type in ("ollama",):
        pkwargs["model"] = args.model
    if args.base_url:
        pkwargs["base_url"] = args.base_url

    if provider_type in ("llama.cpp", "llamacpp", "llama"):
        model_path = args.model_path or config.get("model_path") or config.get("provider_kwargs", {}).get("model_path")
        if not model_path:
            print("ERROR: --model-path required for llama.cpp provider")
            sys.exit(1)
        pkwargs.update({
            "model_path": model_path,
            "llama_bin": args.llama_bin,
            "ngl": args.ngl,
            "use_server": not args.no_server,
            "server_port": args.server_port,
            "use_mmap": not args.no_mmap,
        })
        if args.ctx:
            pkwargs["ctx"] = args.ctx
        if args.threads:
            pkwargs["threads"] = args.threads
        pkwargs["parallel_slots"] = args.parallel_slots

    pkwargs.update(config.get("provider_kwargs", {}))

    # Validate API keys
    if provider_type in env_map and not pkwargs.get("api_key"):
        print(f"ERROR: API key required. Set --api-key or {env_map[provider_type]}")
        sys.exit(1)

    # Create provider
    log.info("Loading provider: %s", provider_type)
    provider = create_provider(provider_type, **pkwargs)

    # Show profile and exit
    if args.profile:
        profile = getattr(provider, "profile", None)
        if profile:
            print(profile)
        else:
            print(f"Provider: {type(provider).__name__}")
        return

    # Save config
    if args.save_config:
        with open(args.save_config, "w") as f:
            json.dump({"provider": provider_type, "provider_kwargs": pkwargs}, f, indent=2)
        log.info("Config saved to %s", args.save_config)

    # Memory
    memory = None
    if not args.no_memory:
        from plex.memory import PlexMemory
        db = args.memory_db or config.get("memory_db") or "plex_memory.db"
        memory = PlexMemory(db)

    engine = PlexEngine(provider, config=config)

    # ----------------------------------------------------------------
    # Interactive mode
    # ----------------------------------------------------------------
    if args.interactive:
        print("\n" + "=" * 60)
        print("  Plex — Universal LLM Agent  v3.1")
        print("  'help' for commands  •  'exit' to quit")
        print("=" * 60 + "\n")

        while True:
            try:
                user_input = input("plex> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                print("Goodbye!")
                break
            if user_input.lower() == "help":
                print("""
Commands:
  <task>                 Execute a task (mode auto-detected)
  --mode <m> <task>      Force mode: code | research | chat | pipeline
  providers              List providers
  health                 System health check
  memory [query]         Search memory
  history                Recent tasks
  profile                Model profile info
  clear                  Clear screen
  exit                   Quit
                """)
                continue
            if user_input.lower() == "providers":
                print("\n".join(f"  - {p}" for p in list_providers()))
                continue
            if user_input.lower() == "health":
                print(json.dumps(engine.health(), indent=2, default=str))
                continue
            if user_input.lower() == "profile":
                p = getattr(provider, "profile", None)
                print(str(p) if p else "No profile (cloud provider)")
                continue
            if user_input.lower() == "history":
                for i, h in enumerate(engine.history[-10:], 1):
                    print(f"{i}. [{h['mode']}] {h['task'][:60]}... ({h['duration']:.1f}s)")
                continue
            if user_input.lower().startswith("memory"):
                q = user_input[6:].strip() or "recent"
                if memory:
                    for e in memory.search(q, top_k=5):
                        print(f"  [{e.memory_type}] {e.content[:120]}")
                else:
                    print("Memory disabled (--no-memory)")
                continue
            if user_input.lower() == "clear":
                os.system("cls" if os.name == "nt" else "clear")
                continue

            mode = "auto"
            task = user_input
            if user_input.startswith("--mode "):
                parts = user_input.split(" ", 2)
                if len(parts) >= 3:
                    mode, task = parts[1], parts[2]

            # Inject memory context
            if memory:
                mem_ctx = memory.build_context(task, top_k=2, max_chars=800)
                if mem_ctx:
                    task = f"{mem_ctx}\n\n{task}"

            print(f"\n[{mode} mode...]\n")
            result = engine.execute(task, mode=mode, max_tokens=args.max_tokens,
                                    temperature=args.temperature,
                                    memory=memory, parallel_slots=args.parallel_slots)
            print(result["output"])
            if "subtasks" in result:
                print(f"\n[Swarm: {len(result['subtasks'])} subtasks | "
                      f"agents: {', '.join(result.get('agents_used', []))} | "
                      f"{result['duration']:.1f}s]\n")
            else:
                print(f"\n[{result['duration']:.1f}s via {result['provider']}]\n")

            if memory:
                memory.log_task(user_input, result["output"][:300],
                                result["duration"], result["mode"])
        return

    # ----------------------------------------------------------------
    # Single prompt mode
    # ----------------------------------------------------------------
    if not args.prompt:
        print("ERROR: --prompt required (or use --interactive)")
        parser.print_help()
        sys.exit(1)

    task = args.prompt
    if memory:
        mem_ctx = memory.build_context(task, top_k=2, max_chars=800)
        if mem_ctx:
            task = f"{mem_ctx}\n\n{task}"

    if args.stream:
        for chunk in engine.stream(task, max_tokens=args.max_tokens, temperature=args.temperature):
            print(chunk, end="", flush=True)
        print()
    else:
        result = engine.execute(task, mode=args.mode, max_tokens=args.max_tokens,
                                temperature=args.temperature)
        print(result["output"])
        log.info("Done in %.1fs via %s", result["duration"], result["provider"])

    if memory:
        memory.log_task(args.prompt, result.get("output", "")[:300] if not args.stream else "",
                        result.get("duration", 0) if not args.stream else 0, args.mode)


if __name__ == "__main__":
    main()
