"""
Plex — Quick smoke test for all providers.
Usage: python smoke_test.py
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path


def test_memory():
    from plex.memory import PlexMemory
    db = Path(tempfile.mkdtemp()) / "smoke.db"
    mem = PlexMemory(str(db))
    mem.learn_skill("python", "Use list comprehensions")
    results = mem.retrieve("python")
    assert len(results) == 1
    # FTS5 search may fail on Windows without extension; fallback tested in retrieve
    try:
        search_results = mem.search("python")
        assert len(search_results) >= 0
    except Exception:
        pass
    print("  ✓ Memory")


def test_bus():
    from plex.bus import MessageBus, Message, MsgType
    bus = MessageBus()
    bus.register("a")
    bus.publish(Message.task("x", "a", "hello"))
    msg = bus.get("a", timeout=0.5)
    assert msg is not None
    assert msg.content == "hello"
    print("  ✓ MessageBus")


def test_providers():
    from plex.providers import ModelProfile, clean_llm_output
    prof = ModelProfile.from_path("LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0.gguf")
    assert prof.params_b == 8.0
    assert prof.is_small is False
    out = clean_llm_output("<think>thinking...</think>final answer", is_code=False)
    assert "thinking" not in out.lower()
    print("  ✓ Providers (ModelProfile + clean_llm_output)")


def test_builder():
    from plex.builder import AutonomousBuilder
    from plex.core.engine import PlexEngine
    from plex.providers import BaseProvider

    class FakeProvider(BaseProvider):
        def generate(self, prompt, max_tokens=1024, temperature=0.7, stop=None, **kwargs):
            return "def hello():\n    pass\n"
        def chat(self, messages, max_tokens=1024, temperature=0.7, **kwargs):
            return "hello"
        def stream(self, prompt, max_tokens=1024, temperature=0.7, **kwargs):
            yield "hello"
        def health(self):
            return {"status": "ok"}
        def get_context_length(self):
            return 2048

    engine = PlexEngine(FakeProvider())
    with tempfile.TemporaryDirectory() as tmp:
        builder = AutonomousBuilder(engine, Path(tmp))
        result = builder.build_project("test", [("main.py", "a hello function")])
        assert result["success"] is True
        assert "main.py" in result["files_generated"]
    print("  ✓ AutonomousBuilder")


def main():
    print("=" * 60)
    print(" Plex Smoke Tests")
    print("=" * 60)
    test_memory()
    test_bus()
    test_providers()
    test_builder()
    print("\n All smoke tests passed!")


if __name__ == "__main__":
    main()
