"""
MCP Universal LLM Agent Server — Tools
======================================
Execution tools: bash, python, file operations, web search/fetch.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import httpx


class BashTool:
    def __init__(self, work_dir: str = "."):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def run(self, command: str, timeout: int = 60) -> Dict[str, Any]:
        shell = ["powershell", "-NoProfile", "-Command"] if os.name == "nt" else ["bash", "-c"]
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            result = subprocess.run(
                shell + [command],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(self.work_dir),
                creationflags=flags,
            )
            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"error": "Timeout", "stdout": "", "stderr": "", "returncode": -1}
        except Exception as e:
            return {"error": str(e), "stdout": "", "stderr": "", "returncode": -1}


class PythonTool:
    def __init__(self, work_dir: str = "."):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def run(self, code: str, timeout: int = 30) -> Dict[str, Any]:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8", dir=str(self.work_dir))
        tmp.write(code)
        tmp.close()
        try:
            result = subprocess.run(
                [sys.executable, tmp.name],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(self.work_dir),
            )
            return {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"error": "Timeout", "stdout": "", "stderr": "", "returncode": -1}
        except Exception as e:
            return {"error": str(e), "stdout": "", "stderr": "", "returncode": -1}
        finally:
            try:
                os.unlink(tmp.name)
            except Exception:
                pass


class FileOpsTool:
    def __init__(self, work_dir: str = "."):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def read(self, path: str) -> Dict[str, Any]:
        try:
            target = self._resolve(path)
            return {"content": target.read_text(encoding="utf-8", errors="replace")}
        except Exception as e:
            return {"error": str(e)}

    def write(self, path: str, content: str) -> Dict[str, Any]:
        try:
            target = self._resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return {"bytes_written": len(content.encode("utf-8"))}
        except Exception as e:
            return {"error": str(e)}

    def list_dir(self, path: str = ".") -> Dict[str, Any]:
        try:
            target = self._resolve(path)
            entries = []
            for p in target.iterdir():
                entries.append({"name": p.name, "is_dir": p.is_dir(), "size": p.stat().st_size if p.is_file() else 0})
            return {"entries": entries}
        except Exception as e:
            return {"error": str(e)}

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        return self.work_dir / p


class WebSearchTool:
    def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        try:
            from duckduckgo_search import DDGS
            with DDGS() as ddgs:
                results = ddgs.text(query, max_results=max_results)
            return [{"title": r["title"], "body": r["body"], "href": r.get("href", "")} for r in results]
        except Exception as e:
            return [{"error": str(e)}]


class WebFetchTool:
    def fetch(self, url: str) -> Dict[str, Any]:
        try:
            r = httpx.get(url, follow_redirects=True, timeout=30)
            r.raise_for_status()
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(r.text, "html.parser")
            for tag in soup(["script", "style", "nav"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return {
                "title": soup.title.string if soup.title else "",
                "text": text[:15000],
                "url": str(r.url),
            }
        except Exception as e:
            return {"error": str(e)}


class SearxNGTool:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=30.0)

    def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        try:
            r = self._client.get(
                f"{self.base_url}/search",
                params={"q": query, "format": "json"},
            )
            r.raise_for_status()
            results = r.json().get("results", [])[:max_results]
            return [{"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")} for r in results]
        except Exception as e:
            return [{"error": str(e)}]
