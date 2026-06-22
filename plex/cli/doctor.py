"""
Plex — Provider health diagnostics.
Checks all configured providers and reports status.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from plex.providers import create_provider, list_providers


def check_provider(provider_type: str, **kwargs) -> dict:
    """Check a single provider's health."""
    result = {"provider": provider_type, "healthy": False, "error": None, "details": {}}
    try:
        provider = create_provider(provider_type, **kwargs)
        health = provider.health()
        result["details"] = health
        result["healthy"] = health.get("status") in ("ok", "cli_mode")
    except Exception as e:
        result["error"] = str(e)
    return result


def main():
    parser = argparse.ArgumentParser(description="Plex Provider Diagnostics")
    parser.add_argument("--config", help="JSON config file")
    parser.add_argument("--provider", help="Check specific provider")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    config = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            config = json.load(f)

    results = []

    if args.provider:
        # Check specific provider
        pkwargs = config.get("provider_kwargs", {})
        results.append(check_provider(args.provider, **pkwargs))
    else:
        # Check all available provider schemas
        for name in ["llama.cpp", "openai", "ollama"]:
            pkwargs = {}
            if name == "llama.cpp":
                pkwargs = {
                    "model_path": config.get("model_path", "model.gguf"),
                    "llama_bin": config.get("llama_bin", "llama-cli"),
                }
            elif name == "openai":
                pkwargs = {"model": "gpt-4o", "api_key": config.get("api_key", "")}
            elif name == "ollama":
                pkwargs = {"model": "llama3", "base_url": config.get("base_url", "http://localhost:11434")}
            results.append(check_provider(name, **pkwargs))

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print("=" * 60)
        print(" Plex Provider Diagnostics")
        print("=" * 60)
        for r in results:
            status = "✓" if r["healthy"] else "✗"
            print(f"\n{status} {r['provider']}")
            if r["error"]:
                print(f"   Error: {r['error']}")
            else:
                for k, v in r["details"].items():
                    print(f"   {k}: {v}")
        print("\n" + "=" * 60)

    sys.exit(0 if all(r["healthy"] for r in results) else 1)


if __name__ == "__main__":
    main()
