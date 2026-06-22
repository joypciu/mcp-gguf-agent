"""
Plex - Autonomous multi-file project builder.
"""
from __future__ import annotations

import ast
import logging
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from plex.core.engine import PlexEngine
from plex.memory import PlexMemory

log = logging.getLogger("plex.builder")


class AutonomousBuilder:
    """Builds multi-file projects from natural language specs."""

    def __init__(self, engine: PlexEngine, output_dir: Path, memory: Optional[PlexMemory] = None):
        self.engine = engine
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.memory = memory

    def build_project(self, spec: str, files: List[tuple[str, str]]) -> Dict[str, Any]:
        """
        Build a project.
        files: list of (filename, description) tuples.
        """
        start = time.time()
        generated: Dict[str, str] = {}

        for fname, desc in files:
            log.info("Generating %s — %s", fname, desc)
            code = self._generate_file(spec, fname, desc, generated)
            fpath = self.output_dir / fname
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(code, encoding="utf-8")
            generated[fname] = code

        # Validate
        valid, errors = self._validate_python(generated)
        duration = time.time() - start

        if self.memory:
            self.memory.log_task(spec, f"Built {len(generated)} files", duration, "build")

        return {
            "success": valid,
            "files_generated": list(generated.keys()),
            "errors": errors,
            "duration": round(duration, 2),
        }

    def _generate_file(self, spec: str, fname: str, desc: str,
                       existing: Dict[str, str]) -> str:
        context = self._build_context(existing, fname)
        prompt = (
            f"You are writing {fname} for a project.\n"
            f"Project spec: {spec}\n"
            f"File purpose: {desc}\n"
            f"{context}\n"
            f"Write ONLY the complete file content. No explanations outside the code.\n\n"
            f"```{Path(fname).suffix.lstrip('.') or 'python'}\n"
        )
        raw = self.engine.provider.generate(prompt, max_tokens=4096, temperature=0.15, is_code=True)
        return self._best_extract(raw, fname)

    def _build_context(self, existing: Dict[str, str], current_fname: str) -> str:
        if not existing:
            return ""
        lines = ["Existing files (signatures only):"]
        for name, code in existing.items():
            if name == current_fname:
                continue
            sigs = self._extract_signatures(code)
            lines.append(f"  {name}:\n    " + "\n    ".join(sigs))
        return "\n".join(lines)

    def _extract_signatures(self, code: str) -> List[str]:
        """Extract function/class signatures via AST."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
        sigs = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                args = [a.arg for a in node.args.args]
                sigs.append(f"def {node.name}({', '.join(args)})")
            elif isinstance(node, ast.ClassDef):
                sigs.append(f"class {node.name}")
        return sigs

    def _best_extract(self, raw: str, fname: str) -> str:
        """Pick the largest code block from model output."""
        # Try fenced code blocks
        pattern = re.compile(r'```(?:\w+)?\n(.*?)\n```', re.DOTALL)
        blocks = pattern.findall(raw)
        if blocks:
            return max(blocks, key=len).strip()
        # No fence — return everything
        return raw.strip()

    def _validate_python(self, files: Dict[str, str]) -> tuple[bool, List[str]]:
        errors = []
        for name, code in files.items():
            if not name.endswith(".py"):
                continue
            try:
                ast.parse(code)
            except SyntaxError as e:
                errors.append(f"{name}: {e}")
        return (len(errors) == 0, errors)
