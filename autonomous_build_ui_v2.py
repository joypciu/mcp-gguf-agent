#!/usr/bin/env python3
"""
Plex Autonomous UI Build v2 — Uses llama-server for clean HTTP API access
and the AutonomousBuilder for verified, self-correcting file generation.
"""

import sys
from pathlib import Path

sys.path.insert(0, r"P:\mcp_gguf_agent")

from plex.providers import create_provider
from plex.core.engine import PlexEngine
from plex.builder import AutonomousBuilder

BUILD_DIR = Path(r"P:\mcp_gguf_agent\autonomous_builds")
PROJECT_NAME = "plexnotes"
PROJECT_DIR = BUILD_DIR / PROJECT_NAME

SPEC = """Create "PlexNotes" — a desktop note-taking application in Python using tkinter and SQLite.

Requirements:
1. Notebook hierarchy: Create notebooks, each containing multiple notes
2. Left sidebar: ttk.Treeview showing Notebooks as parent nodes and Notes as children
3. Right panel: tk.Text widget with scrollbar for editing note content
4. Text formatting: Bold, Italic, Underline via tk.Text tag_config and tag_add on selected text
5. Tagging: Add tags to notes; show tags in UI; filter notes by tag
6. Search: Full-text search across note titles and content, filter treeview results
7. Themes: Dark/Light mode toggle that changes widget colors
8. Persistence: SQLite database (notebooks, notes, tags, note_tags tables)
9. Toolbar: Buttons for New Notebook, New Note, Delete, Save, Bold, Italic, Underline, Search, Theme Toggle
10. Status bar: Show current notebook name, total note count, word count of current note
11. Keyboard shortcuts: Ctrl+B bold, Ctrl+I italic, Ctrl+S save
12. Import/Export: Export note to .md file
13. Standard library ONLY (tkinter, sqlite3, datetime, pathlib, json)
"""

FILES = [
    (
        "plexnotes/__init__.py",
        "Package init. Set __version__ = '1.0.0' and module docstring."
    ),
    (
        "plexnotes/database.py",
        "SQLite persistence layer. Classes/Functions: Database with methods create_notebook, get_notebooks, delete_notebook, create_note, get_notes_by_notebook, get_note, update_note, delete_note, search_notes, add_tag, get_all_tags, get_note_tags, add_tag_to_note, remove_tag_from_note, get_note_count. Use sqlite3 with context managers. Handle foreign keys. Return data as dicts."
    ),
    (
        "plexnotes/models.py",
        "Pure data models using dataclasses: Notebook(id, title, created_at), Note(id, notebook_id, title, content, created_at, updated_at), Tag(id, name). Helper functions for serialization to/from dict."
    ),
    (
        "plexnotes/ui.py",
        """Main tkinter UI class PlexNotesApp(tk.Tk or Frame).
        
Layout:
- Top toolbar frame with ttk.Buttons: New Notebook, New Note, Delete, Save, Bold, Italic, Underline, Search entry+button, Theme toggle
- ttk.PanedWindow: left pane ttk.Treeview (Notebooks -> Notes hierarchy); right pane has ttk.Entry for title and tk.Text with scrollbar for body
- Bottom status bar ttk.Label showing current notebook, note count, word count

Behavior:
- Treeview selection changes load note title/content into editor
- Text widget uses tag_config for 'bold', 'italic', 'underline' and tag_add on selected ranges
- Ctrl+B/I/S keyboard bindings call formatting methods
- Theme toggle sets background/foreground colors on widgets
- Search filters treeview items based on note titles/content
- Auto-save note when switching notes or on explicit save button
- New Notebook prompts for name via simpledialog
- New Note prompts for title, adds under selected notebook
"""
    ),
    (
        "plexnotes/main.py",
        "Entry point. Import PlexNotesApp from ui, create root tk.Tk, set title 'PlexNotes', geometry 1200x800, start mainloop."
    ),
    (
        "plexnotes/__main__.py",
        "Module entry point: from .main import main; main()"
    ),
    (
        "tests/test_database.py",
        "pytest tests for Database class using tempfile.TemporaryDirectory. Test: create_notebook, create_note, get_notes_by_notebook, update_note, delete_note, search_notes, tags. All standard library only (sqlite3 built-in)."
    ),
]


def main():
    print("=" * 70)
    print("  PLEX AUTONOMOUS UI BUILD v2")
    print("  Using llama-server HTTP API + AutonomousBuilder")
    print("=" * 70)

    import shutil
    if PROJECT_DIR.exists():
        shutil.rmtree(PROJECT_DIR)
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[INIT] Starting llama-server (clean HTTP API)...")
    provider = create_provider(
        "llama.cpp",
        model_path=r"P:\LFM2.5-8B-A1B-Uncensored-Gaston-Q8_0.gguf",
        llama_bin=r"P:\llama cpp\llama-b9534-bin-win-cuda-13.3-x64\llama-server.exe",
        ngl=99, ctx=8192, use_server=True, server_port=8081,
    )
    engine = PlexEngine(provider)
    print("[INIT] Provider ready:", provider.health())

    builder = AutonomousBuilder(engine, PROJECT_DIR)
    result = builder.build_project(SPEC, FILES)

    print("\n" + "=" * 70)
    print("BUILD SUMMARY")
    print("=" * 70)
    print(f"Success: {result['success']}")
    print(f"Files generated: {len(result['files_generated'])}")
    for r in result["results"]:
        status = "OK" if r["ok"] else "FAIL"
        print(f"  [{status}] {r['file']}")
        if r["error"]:
            print(f"      -> {r['error']}")

    # List all files
    print(f"\nProject tree: {PROJECT_DIR}")
    for f in sorted(PROJECT_DIR.rglob("*.py")):
        rel = f.relative_to(PROJECT_DIR)
        print(f"  {rel} ({f.stat().st_size} bytes)")

    print("=" * 70)


if __name__ == "__main__":
    main()
