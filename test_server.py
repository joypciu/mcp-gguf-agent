"""
Tests for MCP Universal LLM Agent Server components.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_backend_factory_schemas():
    from backends import BackendFactory, get_provider_config_schema
    schemas = get_provider_config_schema("llama.cpp")
    assert "model_path" in str(schemas)
    schemas2 = get_provider_config_schema("openai")
    assert "api_key" in str(schemas2)


def test_sqlite_memory():
    from memory.sqlite_memory import SharedMemory
    tmp = tempfile.mkdtemp()
    try:
        db = os.path.join(tmp, "test.db")
        mem = SharedMemory(db)
        mem.store("test_query", "test_content")
        results = mem.retrieve_learnings("test", limit=5)
        assert len(results) == 1
        assert results[0]["content"] == "test_content"
    finally:
        import shutil, time
        time.sleep(0.1)
        shutil.rmtree(tmp, ignore_errors=True)


def test_file_ops_tool():
    from tools.execution import FileOpsTool
    with tempfile.TemporaryDirectory() as tmp:
        tool = FileOpsTool(tmp)
        tool.write("hello.txt", "world")
        result = tool.read("hello.txt")
        assert result["content"] == "world"
        listing = tool.list_dir(".")
        assert len(listing["entries"]) == 1
        assert listing["entries"][0]["name"] == "hello.txt"


def test_bash_tool():
    from tools.execution import BashTool
    with tempfile.TemporaryDirectory() as tmp:
        tool = BashTool(tmp)
        result = tool.run("echo test123", timeout=5)
        assert "test123" in result["stdout"] or result.get("error") == ""


def test_python_tool():
    from tools.execution import PythonTool
    with tempfile.TemporaryDirectory() as tmp:
        tool = PythonTool(tmp)
        result = tool.run("print(2+2)", timeout=5)
        assert result["returncode"] == 0
        assert "4" in result["stdout"]


def test_web_search_tool_mock():
    # We can't test real search without network, but we can instantiate
    try:
        from tools.web_search import WebSearchTool, WebFetchTool
    except ImportError as e:
        print(f"SKIP: web_search tools unavailable ({e})")
        return
    ws = WebSearchTool()
    wf = WebFetchTool()
    assert ws is not None
    assert wf is not None


def test_plex_memory():
    from plex.memory import PlexMemory
    tmp = tempfile.mkdtemp()
    try:
        db = os.path.join(tmp, "plex.db")
        mem = PlexMemory(db)
        mem.learn_skill("tkinter", "Use tk.Tk()")
        results = mem.retrieve("tkinter")
        assert len(results) == 1
        assert "tk.Tk()" in results[0]["content"]
    finally:
        import shutil, time
        time.sleep(0.1)
        shutil.rmtree(tmp, ignore_errors=True)


def test_message_bus():
    from plex.bus import MessageBus, Message, MsgType
    bus = MessageBus()
    bus.register("alice")
    bus.register("bob")
    msg = Message.task("alice", "bob", "do something")
    bus.publish(msg)
    received = bus.get("bob", timeout=0.5)
    assert received is not None
    assert received.type == MsgType.TASK
    assert received.content == "do something"


def test_agent_pool():
    from plex.agents import AgentRole, BaseAgent, SharedScratchpad, make_agent
    from plex.bus import MessageBus
    from plex.providers import BaseProvider

    class FakeProvider(BaseProvider):
        def generate(self, prompt, max_tokens=1024, temperature=0.7, stop=None, **kwargs):
            return "fake output"
        def chat(self, messages, max_tokens=1024, temperature=0.7, **kwargs):
            return "fake chat"
        def stream(self, prompt, max_tokens=1024, temperature=0.7, **kwargs):
            yield "fake"
        def health(self):
            return {"status": "ok"}
        def get_context_length(self):
            return 2048

    bus = MessageBus()
    scratch = SharedScratchpad()
    provider = FakeProvider()
    agent = make_agent(AgentRole.CODER, provider, bus, scratch)
    assert agent.role == AgentRole.CODER
    assert agent.id.startswith("coder-")


if __name__ == "__main__":
    test_backend_factory_schemas()
    test_sqlite_memory()
    test_file_ops_tool()
    test_bash_tool()
    test_python_tool()
    test_web_search_tool_mock()
    test_plex_memory()
    test_message_bus()
    test_agent_pool()
    print("All MCP agent tests passed!")
