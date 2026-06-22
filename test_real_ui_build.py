"""
Real test: user instructs Plex to build a UI Python app using the LFM2.5-8B local model.
No human assistance — Plex must do it all on its own.
"""

import logging
import sys
from pathlib import Path

# Setup logging so we see exactly what happens
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
# Silence noisy libs
for lib in ("httpx", "httpcore", "primp"):
    logging.getLogger(lib).setLevel(logging.WARNING)

from plex.providers import LlamaCppProvider
from plex.memory import PlexMemory
from plex.builder import AutonomousBuilder
from plex.core.engine import PlexEngine

# ── User configuration ────────────────────────────────────────────────────────
MODEL_PATH = r"P:\LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0.gguf"
LLAMA_BIN  = r"P:\llama cpp\llama-b9534-bin-win-cuda-13.3-x64\llama-cli.exe"
OUTPUT_DIR = Path(r"P:\mcp_gguf_agent\autonomous_builds\notepad_app")

# ── User's task (plain English, no code hints) ────────────────────────────────
USER_TASK = """
Build a Python desktop notes application called PlexNotes.
It should have a full tkinter GUI with:
- A main window with a title bar showing "PlexNotes"
- A text area where the user can type and edit notes
- A toolbar with buttons: New, Open, Save, Save As, Exit
- File operations that work with .txt files using standard file dialogs
- A status bar at the bottom showing the current file name and word count
- Keyboard shortcuts: Ctrl+S to save, Ctrl+N for new, Ctrl+O to open
- Ask "do you want to save?" when closing with unsaved changes
The app should be fully functional and runnable with: python main.py
"""

# ── Files the builder should produce ─────────────────────────────────────────
FILES_TO_BUILD = [
    # Supporting modules first — main.py must be last (entry-point ordering)
    ("editor.py",    "TextEditor class — wraps tkinter Text widget with undo/redo, word count, modification tracking, and Ctrl+Z/Ctrl+Y keyboard bindings"),
    ("toolbar.py",   "Toolbar class — creates a tk.Frame with New/Open/Save/SaveAs/Exit buttons; each button calls a callback passed in from the parent"),
    ("statusbar.py", "StatusBar class — bottom tk.Frame with two Labels: one for filename, one for live word count; update(filename, words) method to refresh"),
    ("fileops.py",   "FileOperations class — wraps tkinter.filedialog.askopenfilename and asksaveasfilename; read_file(path) and write_file(path, text) methods"),
    # Entry-point: generated last so it can import all other modules
    ("main.py",      (
        "Entry point for PlexNotes. Import TextEditor from editor, Toolbar from toolbar, "
        "StatusBar from statusbar, FileOperations from fileops. "
        "Create a tk.Tk() root window titled 'PlexNotes', instantiate all four classes, "
        "wire toolbar callbacks to file operations and editor, attach the status bar, "
        "add Ctrl+S/Ctrl+N/Ctrl+O keyboard shortcuts, prompt to save on close, "
        "then call root.mainloop()."
    )),
]

# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("  PLEX — Real UI Build Test")
print("  Model: LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0 (Q8_0, ~8.4 GB)")
print("  Task:  Build PlexNotes — a tkinter text editor")
print("=" * 70)
print()
print("USER COMMAND:")
print(USER_TASK.strip())
print()
print("=" * 70)
print()

# ── Create provider (user would just pick llama.cpp) ─────────────────────────
print("[Plex] Loading local model via llama-server...")
provider = LlamaCppProvider(
    model_path=MODEL_PATH,
    llama_bin=LLAMA_BIN,
    ngl=99,            # full GPU offload
    use_server=True,
    server_port=8081,
    parallel_slots=1,  # single slot for this model (8B Q8 fills the VRAM)
)

print("[Plex] Provider ready:", provider.health())
print()

# ── Memory ────────────────────────────────────────────────────────────────────
memory = PlexMemory(str(OUTPUT_DIR.parent / "plex_memory.db"))
memory.learn_skill(
    "tkinter_app",
    "tkinter apps use Tk() root, pack()/grid() layout, StringVar/BooleanVar, filedialog, messagebox",
    "root = tk.Tk(); root.mainloop()"
)
memory.remember("LFM2.5-8B outputs visible reasoning as plain prose before the code fence — Plex strips it automatically")

# ── Engine + Builder ──────────────────────────────────────────────────────────
engine  = PlexEngine(provider)
builder = AutonomousBuilder(engine, OUTPUT_DIR, memory=memory)

print("[Plex] Starting autonomous build...")
print(f"[Plex] Output directory: {OUTPUT_DIR}")
print(f"[Plex] Files to generate: {[f[0] for f in FILES_TO_BUILD]}")
print()

result = builder.build_project(
    spec=USER_TASK.strip(),
    files=FILES_TO_BUILD,
)

# ── Report ────────────────────────────────────────────────────────────────────
print()
print("=" * 70)
print("  BUILD RESULT")
print("=" * 70)
print(f"  Success:   {result['success']}")
print(f"  Directory: {result['project_dir']}")
print()
for r in result["results"]:
    status = "✓" if r["ok"] else "✗"
    err    = f"  → {r['error']}" if r.get("error") else ""
    print(f"  {status} {r['file']}{err}")

print()
if result["success"]:
    print("[Plex] Build complete. Run with:")
    print(f"  cd {result['project_dir']}")
    print("  python main.py")
else:
    generated = result["files_generated"]
    print(f"[Plex] Partial build: {len(generated)}/{len(FILES_TO_BUILD)} files generated")
    if generated:
        print("  Generated:", generated)

# ── Show generated file sizes ─────────────────────────────────────────────────
print()
print("Generated file sizes:")
for fname, _ in FILES_TO_BUILD:
    p = OUTPUT_DIR / fname
    if p.exists():
        lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        print(f"  {fname:20s}  {lines:4d} lines")
    else:
        print(f"  {fname:20s}  (not generated)")
