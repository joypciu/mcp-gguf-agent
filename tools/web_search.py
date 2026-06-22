"""
MCP Universal LLM Agent Server — Web Search Tools
"""
from __future__ import annotations

from typing import Any, Dict, List

from duckduckgo_search import DDGS
import httpx


class WebSearchTool:
    def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        try:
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
