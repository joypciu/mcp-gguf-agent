"""
Real test #2: user instructs Plex to build a UI Python app using the local GGUF model.
No human assistance — Plex must do it all on its own.
App: PlexCalc — a calculator with a full tkinter GUI.
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
for lib in ("httpx", "httpcore", "primp"):
    logging.getLogger(lib).setLevel(logging.WARNING)

from plex.providers import LlamaCppProvider
from plex.memory import PlexMemory
from plex.builder import AutonomousBuilder
from plex.core.engine import PlexEngine

# ── User configuration ────────────────────────────────────────────────────────
MODEL_PATH = r"P:\LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0.gguf"
LLAMA_BIN  = r"P:\llama cpp\llama-b9534-bin-win-cuda-13.3-x64\llama-cli.exe"
OUTPUT_DIR = Path(r"P:\mcp_gguf_agent\autonomous_builds\calc_app")

# ── User's task ───────────────────────────────────────────────────────────────
USER_TASK = """
Build a Python desktop calculator application called PlexCalc.
It should have a full tkinter GUI with:
- A display area at the top showing the current expression and result
- A grid of buttons: digits 0-9, operators +/-/*/÷, Clear, Backspace, Equals
- Keyboard input support (typing numbers and operators works directly)
- Error handling that shows "Error" in the display for division by zero or invalid expressions
- A history panel on the right side showing the last 10 calculations
- A theme toggle button to switch between light and dark mode
The app should be fully runnable with: python main.py
"""

# ── Files ─────────────────────────────────────────────────────────────────────
FILES_TO_BUILD = [
    ("display.py",  (
        "CalcDisplay class — a tk.Frame containing two tk.Label widgets: "
        "one for the current expression (smaller font, gray) and one for the result (large bold font). "
        "Methods: set_expression(text), set_result(text), clear(), apply_theme(bg, fg)."
    )),
    ("buttons.py",  (
        "ButtonGrid class — a tk.Frame that creates a 5-row × 4-column grid of tk.Button widgets "
        "for digits 0-9, operators (+, -, *, /), Clear (C), Backspace (⌫), decimal (.), and Equals (=). "
        "Takes an on_press(key: str) callback. Methods: apply_theme(bg, fg, btn_bg, btn_fg)."
    )),
    ("history.py",  (
        "HistoryPanel class — a tk.Frame with a tk.Listbox showing the last 10 calculation strings "
        "(e.g. '3 + 4 = 7'). Methods: add_entry(expression, result), clear(), apply_theme(bg, fg)."
    )),
    ("calculator.py", (
        "Calculator class — pure logic, no tkinter. "
        "Attributes: expression (str), result (str). "
        "Methods: press(key: str), evaluate() -> str, clear(), backspace(). "
        "Uses Python's eval() with a try/except for ZeroDivisionError and ValueError. "
        "Replaces '÷' with '/' before eval."
    )),
    # Entry-point last
    ("main.py",     (
        "Entry point for PlexCalc. "
        "Import CalcDisplay from display, ButtonGrid from buttons, HistoryPanel from history, Calculator from calculator. "
        "Create a tk.Tk() root titled 'PlexCalc'. "
        "Instantiate all four classes; place CalcDisplay at top, ButtonGrid in center, HistoryPanel on the right. "
        "Wire ButtonGrid.on_press to Calculator.press; after each press update CalcDisplay. "
        "On Equals, call Calculator.evaluate(), show result in display, add to HistoryPanel. "
        "Bind keyboard keys (0-9, +, -, *, /, Enter, BackSpace, Escape) to Calculator.press. "
        "Add a 'Theme' button that toggles light/dark mode by calling apply_theme on all panels. "
        "Call root.mainloop()."
    )),
]

# ─────────────────────────────────────────────────────────────────────────────

print("=" * 70)
print("  PLEX — Real UI Build Test #2")
print("  Model: LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0 (Q8_0)")
print("  Task:  Build PlexCalc — a tkinter calculator")
print("=" * 70)
print()
print("USER COMMAND:")
print(USER_TASK.strip())
print()
print("=" * 70)
print()

print("[Plex] Loading local model via llama-server...")
provider = LlamaCppProvider(
    model_path=MODEL_PATH,
    llama_bin=LLAMA_BIN,
    ngl=99,
    use_server=True,
    server_port=8081,
    parallel_slots=1,
)

print("[Plex] Provider ready:", provider.health())
print()

memory = PlexMemory(str(OUTPUT_DIR.parent / "plex_memory.db"))
memory.learn_skill(
    "tkinter_layout",
    "Use pack(side=tk.LEFT/RIGHT/TOP/BOTTOM, fill=tk.BOTH, expand=True) or grid(row,column) for layout",
)
memory.learn_skill(
    "tkinter_buttons",
    "tk.Button(parent, text=label, command=callback) — use grid(row=r, column=c, sticky='nsew') in ButtonGrid",
)
memory.remember("LFM2.5-8B outputs visible reasoning prose before the code fence — Plex strips it automatically")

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

print()
print("=" * 70)
print("  BUILD RESULT")
print("=" * 70)
print(f"  Success:   {result['success']}")
print(f"  Directory: {result['project_dir']}")
print()
for r in result["results"]:
    status = "OK" if r["ok"] else "FAIL"
    err    = f"  -> {r['error']}" if r.get("error") else ""
    print(f"  [{status}] {r['file']}{err}")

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

print()
print("Generated file sizes:")
for fname, _ in FILES_TO_BUILD:
    p = OUTPUT_DIR / fname
    if p.exists():
        lines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        print(f"  {fname:20s}  {lines:4d} lines")
    else:
        print(f"  {fname:20s}  (not generated)")
