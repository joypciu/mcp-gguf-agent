# Plex
## Parallel Learning & Execution eXchange — v3.1.0

**Plex** is a self-improving swarm of LLM agents that works with **any** language model — local GGUF files via llama.cpp, Ollama, OpenAI, Anthropic Claude, Google Gemini, or any OpenAI-compatible API.

---

## What is Plex?

Plex takes your task, breaks it into parallel sub-tasks, assigns them to specialized agents, lets those agents talk to each other, and weaves their outputs into a coherent result. It learns from every task it completes.

```
Your Task
    |
    v
[PlannerAgent] --> [CoderAgent   ] ----\
                   [ReviewerAgent] ----\--> [SynthesizerAgent] --> Result
                   [ResearchAgent] ----/
```

Agents run in parallel threads, share a typed `MessageBus`, and write partial results to a `SharedScratchpad`. A `DepGraph` injects completed results into dependent tasks automatically.

**One model. Many agents. Zero waste.**

---

## Proven Results

Two real autonomous builds completed using **LFM2.5-8B local GGUF** (no cloud API, no human assistance):

| Build | Files | Result |
|-------|-------|--------|
| **PlexCalc** — tkinter calculator with history + themes | 5/5 | All syntax-valid, all imports clean |
| **PlexNotes** — tkinter text editor with file I/O | partial | 3/5 on first pass before stop-sequence fix |

---

## Quick Start

### 1. Install

```bash
cd mcp_gguf_agent
pip install -e .
# or without editable install:
pip install -r requirements.txt
```

### 2. Run with Any Provider

```bash
# Local llama.cpp (GPU)
python -m plex --provider llama.cpp \
  --model-path "C:\models\your-model.gguf" \
  --llama-bin "C:\tools\llama.cpp\llama-cli.exe" \
  --prompt "Write a Python web scraper"

# Local llama.cpp (CPU / SSD / HDD — no GPU needed)
python -m plex --provider llama.cpp \
  --model-path "C:\models\your-1b-model.gguf" \
  --llama-bin "C:\tools\llama.cpp\llama-cli.exe" \
  --no-mmap \
  --prompt "Hello world"

# OpenAI
python -m plex --provider openai --model gpt-4o --prompt "Explain recursion"

# Anthropic Claude
python -m plex --provider anthropic --model claude-3-5-sonnet-20241022 --prompt "Review this code"

# Ollama
python -m plex --provider ollama --model llama3 --prompt "Explain quantum computing"
```

### 3. Build a UI Application (Autonomous Mode)

```bash
python -m plex --provider llama.cpp \
  --model-path "C:\models\your-model.gguf" \
  --llama-bin "C:\tools\llama.cpp\llama-cli.exe" \
  --mode build \
  --prompt "Build a tkinter calculator with history and dark mode"
```

### 4. Swarm Mode (Multi-Agent)

```bash
python -m plex --provider llama.cpp \
  --model-path "C:\models\your-model.gguf" \
  --llama-bin "C:\tools\llama.cpp\llama-cli.exe" \
  --mode swarm \
  --parallel-slots 2 \
  --prompt "Design and implement a REST API with auth, rate limiting, and tests"
```

### 5. Interactive Mode

```bash
python -m plex --provider openai --model gpt-4o --interactive

plex> Write a REST API in Flask with JWT auth
plex> --mode code Implement a thread-safe queue
plex> --mode swarm Design a distributed task scheduler
plex> exit
```

---

## Architecture

```
User Input
    |
    v
[Plex CLI / Python API]
    |
    v
[PlexEngine]
    |
    +-- Provider Layer .............. OpenAI, Claude, llama.cpp, Ollama, Gemini
    |     └── ModelProfile .......... auto-detects model size, threads, ctx, mmap
    |     └── Persistent Server ..... llama-server started once, shared across all calls
    |
    +-- SwarmOrchestrator ........... parallel sub-agents via threading
    |     └── PlannerAgent .......... decomposes task into SubTask list
    |     └── CoderAgent ............ generates code, asks Reviewer if confidence < 0.45
    |     └── ReviewerAgent ......... critiques, returns confidence score
    |     └── ResearchAgent ......... gathers context, broadcasts to Coder
    |     └── CriticAgent ........... challenges assumptions
    |     └── SynthesizerAgent ...... merges all results
    |     └── MessageBus ............ typed priority pub/sub (HELP > ANSWER > QUESTION > RESULT)
    |     └── SharedScratchpad ...... thread-safe KV store, agents wait_for() each other
    |     └── DepGraph .............. injects completed results into dependent tasks
    |
    +-- AutonomousBuilder ........... multi-file project generator
    |     └── extract_signatures() .. AST-based context compression (not raw source)
    |     └── _best_extract() ....... picks LARGEST code block from model output
    |     └── generate_with_retry() . feeds exact SyntaxError back to model on failure
    |     └── thinking suppression .. strips prose preamble from thinking models
    |
    +-- PlexMemory .................. SQLite + BM25 retrieval, zero extra deps
          └── 5 tiers: episodic, semantic, procedural, mistake, meta
```

---

## Supported Providers

| Provider | Type | Setup | Context |
|----------|------|-------|---------|
| **llama.cpp** | Local GGUF | `.gguf` file path | Auto (8K–128K) |
| **Ollama** | Local | Ollama server running | Model-dependent |
| **OpenAI** | Cloud | `OPENAI_API_KEY` | 128K (gpt-4o) |
| **Anthropic Claude** | Cloud | `ANTHROPIC_API_KEY` | 200K |
| **Google Gemini** | Cloud | `GOOGLE_API_KEY` | 1M |
| **Any OpenAI-compatible** | API | Custom base URL | Varies |

All providers share a single interface. Switch from cloud to local by changing one flag.

---

## CPU / Low-Resource Mode

Plex works on any hardware. `ModelProfile` auto-detects model size from the filename and configures:

| Model size | Threads | Batch | Context | mmap | Notes |
|-----------|---------|-------|---------|------|-------|
| ≤ 1B | 4 | 128 | 2048 | on | Ultra-light |
| 1B – 3B | 6 | 256 | 4096 | on | SSD/HDD friendly |
| 3B – 7B | 10 | 512 | 8192 | on | Mid-range |
| 7B – 13B | 19 | 512 | 8192 | on | GPU recommended |
| 13B+ | 24 | 512 | 8192 | off | High VRAM |

`mmap` is enabled by default — model loads from disk in ~1s even on spinning HDD; no need to fit in RAM.

---

## Execution Modes

| Mode | Best For |
|------|----------|
| `auto` | General tasks — Plex picks the best mode |
| `code` | Programming — optimized prompts, syntax verification |
| `research` | Information gathering — web search + synthesis |
| `chat` | Direct Q&A |
| `pipeline` | Complex multi-step tasks |
| `swarm` | Large tasks needing multiple specialized agents in parallel |
| `build` | Multi-file project generation |

---

## File Structure

```
mcp_gguf_agent\
├── plex\
│   ├── __init__.py              # PlexEngine, create_provider, ModelProfile, etc.
│   ├── __main__.py              # python -m plex entry point
│   ├── providers\__init__.py    # All LLM backends + ModelProfile + clean_llm_output
│   ├── core\
│   │   ├── engine.py            # PlexEngine — modes, compact vs full prompts
│   │   └── logging.py           # Centralised logging setup
│   ├── cli\main.py              # CLI — argparse, --mode swarm, --parallel-slots, --no-mmap
│   ├── builder\__init__.py      # AutonomousBuilder — multi-file project generator
│   ├── agents\
│   │   ├── __init__.py          # 6 agent roles, BaseAgent, SubTask, ROLE_AFFINITY
│   │   └── swarm.py             # SwarmOrchestrator, AgentPool, DepGraph
│   ├── bus\__init__.py          # MessageBus — typed priority pub/sub
│   └── memory\__init__.py       # PlexMemory — SQLite + BM25
├── pyproject.toml               # pip install -e . support
├── requirements.txt
├── README.md
├── guidance.md
├── handoff.md
├── test_real_ui_build.py        # Real test: PlexNotes (notepad)
├── test_real_ui_build2.py       # Real test: PlexCalc (calculator) — PASSED 5/5
└── autonomous_builds\
    ├── calc_app\                 # PlexCalc — 5 files, all valid
    └── notepad_app\             # PlexNotes — partial reference build
```

---

## Python API

```python
from plex.providers import LlamaCppProvider
from plex.core.engine import PlexEngine
from plex.builder import AutonomousBuilder
from plex.memory import PlexMemory
from pathlib import Path

# Provider — auto-tunes for model size
provider = LlamaCppProvider(
    model_path=r"C:\models\your-model.gguf",
    llama_bin=r"C:\tools\llama.cpp\llama-cli.exe",
    ngl=99,           # GPU layers (0 = CPU only)
    use_server=True,  # recommended
    server_port=8081,
)

# Memory
memory = PlexMemory("plex_memory.db")
memory.learn_skill("tkinter", "Use tk.Tk() root, pack()/grid() layout")

# Engine
engine = PlexEngine(provider)

# Autonomous build
builder = AutonomousBuilder(engine, Path("output/myapp"), memory=memory)
result = builder.build_project(
    spec="A tkinter to-do list app",
    files=[
        ("model.py",  "TodoItem dataclass + SQLite persistence"),
        ("view.py",   "tk.Frame with Listbox and entry fields"),
        ("main.py",   "Import from model and view; wire up and call mainloop()"),
    ],
)
print(result["success"], result["files_generated"])

# Swarm mode
from plex.agents.swarm import SwarmOrchestrator
swarm = SwarmOrchestrator.build(provider, memory)
output = swarm.run("Design and build a REST API with tests")
print(output)
```

---

## Requirements

```
Python 3.11+
httpx>=0.27.0
```

Optional (install with pip):
```
openai>=1.30.0          # for OpenAI / OpenAI-compatible providers
anthropic>=0.25.0       # for Anthropic Claude
google-generativeai>=0.7.0  # for Google Gemini
duckduckgo-search>=7.0.0    # for research mode web search
sentence-transformers       # for vector-based memory search
```

---

## Performance

Tested with **LFM2.5-8B Q8_0** on **RTX 5070 Ti (16GB VRAM)**:

| Metric | Value |
|--------|-------|
| Prompt processing | ~14,800 tokens/s |
| Token generation | ~290 tokens/s |
| VRAM usage | ~8.4 GB |
| Server startup | ~4s (first call) |
| Subsequent calls | ~0s (server stays up) |
| 5-file build time | ~8 minutes |

---

## Local AI Agents Integration

Plex participates in the `local_ai_agents` unified workspace alongside jclaw and localcoder. Place this repo next to the other workspace projects and run orchestrators from the workspace root.

- Standalone real-server test: [`test_plex_standalone.py`](test_plex_standalone.py)
- Shared orchestration: `python orchestrate_build_robust.py`
- Shared model registry: `../.shared_model_registry.json`
- Easy launchers (run from the workspace root):
  - GUI: `python launcher_gui.py` → click **Plex TUI**
  - CLI: `python launcher_cli.py tool plex-tui`

## License

MIT. Built for the future of local AI.

**Plex** — One model. Many agents. Infinite possibilities.
