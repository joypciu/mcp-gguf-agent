# Plex — Guidance & Tutorials

## Table of Contents
1. [Installation](#installation)
2. [First Task Walkthrough](#first-task-walkthrough)
3. [Provider Setup](#provider-setup)
4. [Autonomous Builder](#autonomous-builder)
5. [Swarm Mode](#swarm-mode)
6. [Memory System](#memory-system)
7. [Troubleshooting](#troubleshooting)
8. [Extending Plex](#extending-plex)
9. [Tips for Best Results](#tips-for-best-results)

---

## Installation

### Requirements
- Python 3.11 or newer
- Windows 10/11 (Linux/macOS supported with minor path changes)
- For local models: any CPU works; NVIDIA GPU with CUDA 12+ recommended for speed

### Step-by-Step

```bash
cd P:\mcp_gguf_agent

# Editable install (recommended — lets you edit plex/ directly)
pip install -e .

# Or plain requirements
pip install -r requirements.txt
```

### Verify

```bash
python -m plex --help
python -c "from plex import PlexEngine, AutonomousBuilder, SwarmOrchestrator; print('OK')"
```

---

## First Task Walkthrough

### 1. Local model (GPU)

```bash
python -m plex \
  --provider llama.cpp \
  --model-path "P:\LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0.gguf" \
  --llama-bin "P:\llama cpp\llama-b9534-bin-win-cuda-13.3-x64\llama-cli.exe" \
  --prompt "Write a Python function that calculates Fibonacci numbers"
```

### 2. Local model (CPU only — no GPU)

```bash
python -m plex \
  --provider llama.cpp \
  --model-path "P:\your-1b-model.gguf" \
  --llama-bin "P:\llama cpp\llama-cli.exe" \
  --no-mmap \
  --prompt "Write a hello world script"
```

`ModelProfile` auto-detects the model size from the filename and sets threads, batch size, and context window appropriately. You don't need to set them manually.

### 3. Try execution modes

```bash
# Code mode — better prompts, syntax-verified output
python -m plex --config plex\configs\llamacpp-cuda.json --mode code \
  --prompt "Binary search in Python"

# Swarm mode — multi-agent parallel execution
python -m plex --config plex\configs\llamacpp-cuda.json --mode swarm \
  --prompt "Design and implement a rate limiter with tests"

# Build mode — multi-file project generation
python -m plex --config plex\configs\llamacpp-cuda.json --mode build \
  --prompt "A tkinter to-do list app with SQLite storage"
```

### 4. Interactive mode

```bash
python -m plex --config plex\configs\llamacpp-cuda.json --interactive

plex> Write a REST API in Flask with JWT auth
plex> --mode code Implement a thread-safe queue
plex> --mode swarm Design a distributed task scheduler
plex> --profile
plex> history
plex> exit
```

---

## Provider Setup

### llama.cpp (Local — GPU)

**Prerequisites:** llama.cpp binaries compiled with CUDA, a `.gguf` model file.

```json
{
  "provider": "llama.cpp",
  "provider_kwargs": {
    "model_path": "P:\\LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0.gguf",
    "llama_bin": "P:\\llama cpp\\llama-b9534-bin-win-cuda-13.3-x64\\llama-cli.exe",
    "ngl": 99,
    "use_server": true,
    "server_port": 8081
  }
}
```

Key parameters:
- `ngl` — GPU layers. `99` = everything on GPU. Set to `0` for CPU-only.
- `use_server` — use llama-server (recommended). Much faster than subprocess CLI.
- `parallel_slots` — concurrent generation slots. Use `2` only if you have spare VRAM.

**VRAM for LFM2.5-8B Q8_0:**
- Model weights: ~8.4 GB
- KV cache: ~1 GB per 8K context
- Total: ~9.4 GB → fits in RTX 5070 Ti (16 GB)

### llama.cpp (Local — CPU / SSD / HDD)

Add `--no-mmap` to disable memory-mapping and load fully from file. mmap is on by default and loads the model in ~1s even from spinning disk.

```bash
python -m plex --provider llama.cpp \
  --model-path "P:\tinyllama-1.1b-q4_k_m.gguf" \
  --llama-bin "P:\llama cpp\llama-cli.exe" \
  --no-mmap \
  --prompt "Hello"
```

### OpenAI

```bash
setx OPENAI_API_KEY "sk-..."
python -m plex --provider openai --model gpt-4o --prompt "Hello"
```

Models: `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`, `gpt-3.5-turbo`

### Anthropic Claude

```bash
setx ANTHROPIC_API_KEY "sk-ant-..."
python -m plex --provider anthropic --model claude-3-5-sonnet-20241022 --prompt "Hello"
```

### Google Gemini

```bash
setx GOOGLE_API_KEY "..."
python -m plex --provider google --model gemini-1.5-pro --prompt "Hello"
```

### Ollama

```bash
# 1. Install Ollama (https://ollama.ai) and pull a model
ollama pull llama3

# 2. Run
python -m plex --provider ollama --model llama3 --prompt "Hello"
```

### OpenAI-Compatible APIs (LM Studio, vLLM, etc.)

```bash
python -m plex \
  --provider openai \
  --model your-model-id \
  --base-url http://localhost:1234/v1 \
  --api-key none \
  --prompt "Hello"
```

---

## Autonomous Builder

The `AutonomousBuilder` generates multi-file Python projects file by file, with self-correcting retries.

### How it works

1. **File ordering** — entry-point files (`main.py`, `app.py`) are automatically moved to the end of the build queue so they can import all other modules.
2. **Context compression** — prior generated files are summarised as class/function signatures using `ast.parse()`, keeping context lean and avoiding overflow.
3. **Thinking suppression** — for models with visible reasoning (like LFM2.5), a header is injected telling the model to start immediately with ` ```python `.
4. **Best-block extraction** — `_best_extract()` picks the **largest** code block from the model output, not the first. This avoids being fooled by tiny example snippets in the model's thinking phase.
5. **Self-correction** — each retry feeds the exact `SyntaxError line N: msg` plus the broken code back to the model for a targeted fix.
6. **No stop sequences** — stop tokens are NOT sent to the server. Thinking models write small stub blocks during their internal reasoning; a stop token would fire prematurely and return a 4-line stub instead of the real implementation.

### Python API

```python
from plex.providers import LlamaCppProvider
from plex.core.engine import PlexEngine
from plex.builder import AutonomousBuilder
from plex.memory import PlexMemory
from pathlib import Path

provider = LlamaCppProvider(
    model_path=r"P:\your-model.gguf",
    llama_bin=r"P:\llama cpp\llama-cli.exe",
    ngl=99, use_server=True, server_port=8081,
)
memory = PlexMemory("plex_memory.db")
engine  = PlexEngine(provider)
builder = AutonomousBuilder(engine, Path("output/myapp"), memory=memory)

result = builder.build_project(
    spec="A tkinter to-do list app with SQLite",
    files=[
        ("model.py",  "TodoItem dataclass + SQLite CRUD, connect(path) -> sqlite3.Connection"),
        ("view.py",   "TodoView(tk.Frame) — Listbox + entry + Add/Delete buttons, on_add callback"),
        # main.py always last — it imports from model and view
        ("main.py",   "Import TodoItem from model, TodoView from view. Create tk.Tk() root, "
                      "wire callbacks to model methods, call root.mainloop()."),
    ],
)
print(result["success"], result["files_generated"])
```

### Writing good file descriptions

The quality of descriptions is the main lever you have over output quality.

**Bad description:**
```
"main.py — entry point"
```

**Good description:**
```
"Entry point for PlexCalc. Import CalcDisplay from display, ButtonGrid from buttons,
HistoryPanel from history, Calculator from calculator. Create tk.Tk() root titled
'PlexCalc'. Wire ButtonGrid.on_press to Calculator.press; after each press update
CalcDisplay. On Equals call Calculator.evaluate() and add to HistoryPanel. Bind
keyboard keys. Call root.mainloop()."
```

Rules:
- Name the exact classes and modules the file should import
- Describe the *wiring*, not just the concept
- For the entry-point, always name every other module explicitly
- Keep supporting module descriptions focused on one class and its public methods

---

## Swarm Mode

Swarm mode runs multiple specialized agents in parallel threads, all communicating through a typed `MessageBus`.

### Agents and their roles

| Agent | Role | Behaviour |
|-------|------|-----------|
| `PlannerAgent` | Task decomposition | Breaks the task into `SubTask` list; falls back to keyword-based plan for tiny models |
| `CoderAgent` | Implementation | Generates code; if confidence < 0.45, asks `ReviewerAgent` inline before proceeding |
| `ReviewerAgent` | Code critique | Returns corrected code + confidence score |
| `ResearchAgent` | Context gathering | Broadcasts findings to all agents via `BROADCAST` message |
| `CriticAgent` | Adversarial check | Challenges assumptions, flags edge cases |
| `SynthesizerAgent` | Final assembly | Merges all results into coherent output |

### MessageBus priority order

`HELP > ANSWER > QUESTION > RESULT > PARTIAL > TASK > BROADCAST`

A `CoderAgent` asking for review (`QUESTION`) is processed before a background research broadcast (`BROADCAST`). `HELP` messages (urgent blocker) always jump the queue.

### Python API

```python
from plex.agents.swarm import SwarmOrchestrator
from plex.memory import PlexMemory

memory = PlexMemory("plex_memory.db")
swarm = SwarmOrchestrator.build(
    provider=provider,
    memory=memory,
    roles=["planner", "coder", "reviewer", "researcher"],
    parallel_slots=2,  # if your GPU has spare VRAM
)
result = swarm.run(
    task="Design and implement a REST API with auth and rate limiting",
    context="Use Flask. Tests with pytest.",
)
print(result)
```

---

## Memory System

`PlexMemory` is a SQLite-backed 5-tier memory with pure-Python BM25 retrieval (zero extra dependencies).

| Tier | Stored by | Used for |
|------|-----------|---------|
| `episodic` | Automatically after each task | "What did I do last time?" |
| `semantic` | `memory.remember(fact)` | Concepts, context, domain knowledge |
| `procedural` | `memory.learn_skill(name, desc)` | Reusable patterns and recipes |
| `mistake` | `memory.log_mistake(error, context)` | Errors to avoid repeating |
| `meta` | Internally | Self-model of capabilities |

```python
memory = PlexMemory("plex_memory.db")

# Teach Plex something before a build
memory.learn_skill(
    "tkinter_layout",
    "Use pack(side=tk.LEFT, fill=tk.BOTH, expand=True) or grid(row=r, column=c, sticky='nsew')",
)
memory.remember("This model outputs visible reasoning before code — already stripped by provider")

# Query memory
context_block = memory.build_context("generating tkinter app", top_k=3)
print(context_block)

# Memory is automatically used by AutonomousBuilder when memory= is passed
```

---

## Troubleshooting

### Provider not found

```bash
python -c "from plex.providers import list_providers; print(list_providers())"
# Use exact names: openai, anthropic, llama.cpp, ollama, google
```

### llama-server won't start

Check that `llama-server.exe` (not just `llama-cli.exe`) exists in your llama.cpp bin directory:
```bash
dir "P:\llama cpp\llama-b9534-bin-win-cuda-13.3-x64\llama-server.exe"
```
If missing, download a complete llama.cpp release package.

### CUDA out of memory

1. Reduce GPU layers: use `ngl=50` to offload some layers to CPU
2. Reduce context: `ctx=4096`
3. Use smaller quantization (Q4_K_M instead of Q8_0)
4. Close other GPU applications

### Generated code is a 4-line stub

**Cause:** A stop sequence fired on a small example block the model wrote during its thinking phase.

**Fix:** Already resolved in Plex — the builder sends no stop sequences. If you are calling `provider.generate()` directly, do not pass `stop=["\n\`\`\`\n"]`.

### Generated code starts with `SyntaxError line 1: invalid syntax`

**Cause:** `_best_extract` returned something that wasn't code (prose preamble, artifact comment, markdown header).

**What Plex does:** The self-correcting retry loop feeds the broken code + the exact error back to the model. On attempt 2-3 the model almost always produces valid code.

**If still failing:** Check that the model is generating code at all. Enable DEBUG logging:
```python
import logging; logging.basicConfig(level=logging.DEBUG)
```
Then look for `[GEN]` lines to see raw output length.

### Model detected wrong size (e.g. 1B instead of 8B)

Filenames like `LFM2.5-8B-A1B-...` contain both `8B` and `A1B`. Plex uses dash/underscore-bounded token matching and picks the dominant size. If detection is wrong, check `provider.profile` and file a report.

### Slow generation — model reloading every call

**Cause:** `use_server=False` uses llama-cli subprocess which reloads the model each time.

**Fix:** Always use `use_server=True` (the default). The persistent llama-server starts once and stays up for the session.

### Windows Defender blocking llama-cli.exe

Add exclusion: Windows Security → Virus & threat protection → Exclusions → Add llama cpp folder.

### `ModuleNotFoundError: No module named 'plex'`

```bash
cd P:\mcp_gguf_agent
pip install -e .
# or run from the project root
python -m plex --help
```

---

## Extending Plex

### Adding a new Provider

1. Subclass any existing provider or `BaseProvider` in `plex/providers/__init__.py`
2. Implement `generate()`, `health()`, and optionally `stream()`
3. Register in `PROVIDER_MAP` at the bottom of the file

### Adding a new Agent Role

1. Add to `AgentRole` enum in `plex/agents/__init__.py`
2. Subclass `BaseAgent`, implement `_handle_task()`
3. Add affinity scores to `ROLE_AFFINITY`
4. Register in `make_agent()` factory

### Adding a new Execution Mode

1. Add detection in `PlexEngine._detect_mode()`
2. Add handler method `_my_mode()`
3. Wire in `PlexEngine.execute()`

---

## Tips for Best Results

### Local models

- **Temperature:** 0.1–0.2 for code generation, 0.4 for research, 0.7 for chat
- **Context:** 8192 is the safe default; increase if you need multi-file builds of complex projects
- **Quantization:** Q8_0 for best quality; Q4_K_M if VRAM is tight
- **For thinking models (LFM, Qwen, DeepSeek-R1):** Plex's thinking suppression prompt is auto-applied when `has_thinking=True` is set in `ModelProfile`

### Writing build specs

- Be explicit about class names, module names, and how they connect
- Put entry-points (`main.py`) last in the file list — Plex does this automatically for `main.py`/`app.py`, but you should also write their descriptions last for clarity
- Mention exact method signatures you need if inter-file coupling is tight

### Memory priming

Teach Plex domain knowledge before a build:
```python
memory.learn_skill("sqlalchemy", "Use declarative_base(), Session, and relationship() for ORM")
memory.remember("Always import Optional from typing for Python 3.9 compatibility")
```

The builder retrieves the top-2 most relevant memories before each file generation.

### Cloud APIs

- **gpt-4o:** Best all-rounder, 128K context
- **claude-3-5-sonnet:** Best for coding tasks and multi-file generation
- **gemini-1.5-pro:** Best for very long documents (1M context)
