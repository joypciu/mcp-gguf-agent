#!/usr/bin/env python3
"""
Plex Standalone Test
====================
Test Plex with a real llama-server using the shared model registry.

Usage:
    python test_plex_standalone.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from plex.providers import create_provider
from plex.core.engine import PlexEngine

LLAMA_CPP_DIR = Path("P:/llama cpp/llama-b9534-bin-win-cuda-13.3-x64")
LLAMA_SERVER = LLAMA_CPP_DIR / "llama-server.exe"
MODEL_PATH = Path("P:/gguf models/Qwopus3.5-9B-Coder-MTP-Q6_K.gguf")
PORT = 19191
API_URL = f"http://127.0.0.1:{PORT}/v1"


def start_server() -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            str(LLAMA_SERVER),
            "-m", str(MODEL_PATH),
            "--port", str(PORT),
            "-ngl", "99",
            "-c", "32768",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    print("[Plex Test] llama-server ready")
                    return proc
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError("llama-server failed to start")


def test_generate(provider, prompt: str, max_tokens: int = 256):
    print(f"\n[Plex Test] Generate: {prompt[:60]}...")
    engine = PlexEngine(provider)
    result = engine.execute(prompt, max_tokens=max_tokens)
    output = result["output"]
    print(f"[Plex Test] Result ({result['duration']:.1f}s): {output[:200]!r}")
    assert output.strip(), "Empty output"
    return output


def test_chat(provider):
    print("\n[Plex Test] Chat mode...")
    result = provider.chat(
        [{"role": "user", "content": "What is 5+5? Answer with just the number."}],
        max_tokens=64,
    )
    print(f"[Plex Test] Chat result: {result[:100]}...")
    assert result.strip(), "Empty chat output"


def test_health(provider):
    print("\n[Plex Test] Health check...")
    h = provider.health()
    print(f"[Plex Test] Health: {h}")
    assert h.get("status") == "ok", f"Health failed: {h}"


def main():
    print("=" * 60)
    print("PLEX STANDALONE TEST")
    print("=" * 60)

    proc = start_server()
    try:
        provider = create_provider(
            "openai",
            base_url=API_URL,
            api_key="dummy",
            model="qwopus",
        )

        test_health(provider)
        test_generate(provider, "Write a Python function that returns the factorial of a number.", max_tokens=512)
        test_generate(provider, "Design a minimal REST API for a todo app. List endpoints only.", max_tokens=256)
        test_chat(provider)

        print("\n" + "=" * 60)
        print("PLEX STANDALONE TEST: ALL PASSED")
        print("=" * 60)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
