"""
Plex - SQLite-based memory with BM25 text search.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("plex.memory")


class PlexMemory:
    """
    Tiered memory system:
      - episodic: task logs
      - semantic: skill / concept storage
      - procedural: how-to patterns
      - mistake: failures to avoid
      - meta: system-level observations
    """

    def __init__(self, db_path: str = "plex_memory.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tier TEXT NOT NULL,
                    query TEXT,
                    content TEXT NOT NULL,
                    metadata TEXT,
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_tier ON memory(tier)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_created ON memory(created_at)")
            conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(content, content_rowid=id)")
            conn.commit()

    def learn_skill(self, name: str, description: str):
        self.store("semantic", query=name, content=description)

    def log_task(self, task: str, output: str, duration: float, mode: str = ""):
        self.store("episodic", query=task, content=output,
                   metadata={"duration": duration, "mode": mode})

    def log_mistake(self, task: str, error: str):
        self.store("mistake", query=task, content=error)

    def store(self, tier: str, content: str, query: Optional[str] = None,
              metadata: Optional[Dict] = None):
        created = time.time()
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO memory (tier, query, content, metadata, created_at) VALUES (?, ?, ?, ?, ?)",
                (tier, query or "", content, json.dumps(metadata or {}), created),
            )
            row_id = cur.lastrowid
            conn.execute(
                "INSERT INTO memory_fts (rowid, content) VALUES (?, ?)",
                (row_id, content),
            )
            conn.commit()

    def retrieve(self, query: str, tier: Optional[str] = None, limit: int = 5) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            if tier:
                rows = conn.execute(
                    "SELECT id, tier, query, content, metadata, created_at FROM memory "
                    "WHERE tier = ? ORDER BY created_at DESC LIMIT ?",
                    (tier, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, tier, query, content, metadata, created_at FROM memory "
                    "ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            {
                "id": r[0],
                "tier": r[1],
                "query": r[2],
                "content": r[3],
                "metadata": json.loads(r[4]) if r[4] else {},
                "created_at": r[5],
            }
            for r in rows
        ]

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """BM25 search via FTS5."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT m.id, m.tier, m.query, m.content, m.metadata, m.created_at "
                "FROM memory_fts JOIN memory m ON memory_fts.rowid = m.id "
                "WHERE memory_fts MATCH ? ORDER BY rank LIMIT ?",
                (query, limit),
            ).fetchall()
        return [
            {
                "id": r[0],
                "tier": r[1],
                "query": r[2],
                "content": r[3],
                "metadata": json.loads(r[4]) if r[4] else {},
                "created_at": r[5],
            }
            for r in rows
        ]
