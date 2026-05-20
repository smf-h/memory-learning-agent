import sqlite3
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.memory.tokenizer import normalize_search_text, tokenize_for_search


class MemoryStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def initialize(self) -> None:
        connection = self._connect()
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                  id TEXT PRIMARY KEY,
                  layer TEXT NOT NULL,
                  kind TEXT NOT NULL,
                  domain TEXT,
                  topic TEXT,
                  concept TEXT,
                  content TEXT NOT NULL,
                  dedupe_key TEXT,
                  confidence REAL NOT NULL DEFAULT 0.0,
                  score REAL NOT NULL DEFAULT 1.0,
                  status TEXT NOT NULL DEFAULT 'active',
                  metadata_json TEXT NOT NULL DEFAULT '{}',
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  last_hit_at TEXT,
                  last_decay_at TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                  id TEXT PRIMARY KEY,
                  user_content TEXT NOT NULL,
                  assistant_content TEXT,
                  metadata_json TEXT NOT NULL DEFAULT '{}',
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                  memory_id UNINDEXED,
                  layer UNINDEXED,
                  kind UNINDEXED,
                  search_text
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_vectors (
                  memory_id TEXT PRIMARY KEY,
                  embedding_json TEXT NOT NULL,
                  embedding_model TEXT NOT NULL,
                  content_hash TEXT NOT NULL,
                  updated_at TEXT NOT NULL
                )
                """
            )
            connection.commit()
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def upsert_memory_item(
        self,
        *,
        layer: str,
        kind: str,
        domain: str | None,
        topic: str | None,
        concept: str | None,
        content: str,
        confidence: float,
        score: float | None = None,
        metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        now = now or datetime.now(timezone.utc)
        created_at = now.isoformat()
        dedupe_key = self._build_dedupe_key(kind, domain, topic, concept)
        memory_id = self._memory_id(kind, domain, topic, concept)
        initial_score = score if score is not None else self._initial_score(kind)

        connection = self._connect()
        try:
            existing = connection.execute(
                """
                SELECT * FROM memory_items
                WHERE dedupe_key = ? AND layer = ? AND status = 'active'
                """,
                (dedupe_key, layer),
            ).fetchone()

            if existing:
                memory_id = existing["id"]
                connection.execute(
                    """
                    UPDATE memory_items
                    SET content = ?,
                        confidence = min(1.0, confidence + 0.05),
                        score = score + 1,
                        metadata_json = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (content, self._json_dumps(metadata or {}), created_at, memory_id),
                )
                action = "merged"
            else:
                connection.execute(
                    """
                    INSERT INTO memory_items (
                      id, layer, kind, domain, topic, concept, content,
                      dedupe_key, confidence, score, status, metadata_json,
                      created_at, updated_at, last_hit_at, last_decay_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?)
                    """,
                    (
                        memory_id,
                        layer,
                        kind,
                        domain,
                        topic,
                        concept,
                        content,
                        dedupe_key,
                        confidence,
                        initial_score,
                        self._json_dumps(metadata or {}),
                        created_at,
                        created_at,
                        created_at,
                        created_at,
                    ),
                )
                action = "created"
            self._sync_fts(
                connection,
                memory_id=memory_id,
                layer=layer,
                kind=kind,
                domain=domain,
                topic=topic,
                concept=concept,
                content=content,
            )
            connection.commit()
        finally:
            connection.close()

        return {
            "action": action,
            "memoryLayer": layer,
            "memoryType": kind,
            "memoryId": memory_id,
            "dedupeKey": dedupe_key,
        }

    def get_core_memories(self, limit: int = 20) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM memory_items
                WHERE layer = 'core' AND status = 'active'
                ORDER BY score DESC, updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        finally:
            connection.close()
        return [self._row_to_dict(row) for row in rows]

    def get_memory_item(self, memory_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM memory_items WHERE id = ?",
                (memory_id,),
            ).fetchone()
        finally:
            connection.close()
        return self._row_to_dict(row) if row else None

    def list_active_memory_items(
        self,
        layers: list[str],
        kinds: list[str] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        layer_placeholders = ",".join("?" for _ in layers)
        params: list[Any] = [*layers]
        kind_clause = ""
        if kinds:
            kind_placeholders = ",".join("?" for _ in kinds)
            kind_clause = f" AND kind IN ({kind_placeholders})"
            params.extend(kinds)
        params.append(limit)

        connection = self._connect()
        try:
            rows = connection.execute(
                f"""
                SELECT * FROM memory_items
                WHERE status = 'active'
                  AND layer IN ({layer_placeholders})
                  {kind_clause}
                ORDER BY score DESC, updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        finally:
            connection.close()
        return [self._row_to_dict(row) for row in rows]

    def create_conversation_turn(
        self,
        user_content: str,
        metadata: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        now = now or datetime.now(timezone.utc)
        turn_id = f"turn_{uuid.uuid4().hex}"
        timestamp = now.isoformat()

        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT INTO conversation_turns (
                  id, user_content, assistant_content, metadata_json, created_at, updated_at
                ) VALUES (?, ?, NULL, ?, ?, ?)
                """,
                (
                    turn_id,
                    user_content,
                    self._json_dumps(metadata or {}),
                    timestamp,
                    timestamp,
                ),
            )
            connection.commit()
        finally:
            connection.close()

        return {"turnId": turn_id}

    def complete_conversation_turn(
        self,
        turn_id: str,
        assistant_content: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        now = now or datetime.now(timezone.utc)
        timestamp = now.isoformat()

        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM conversation_turns WHERE id = ?",
                (turn_id,),
            ).fetchone()
            if not row:
                raise ValueError(f"Conversation turn not found: {turn_id}")

            connection.execute(
                """
                UPDATE conversation_turns
                SET assistant_content = ?, updated_at = ?
                WHERE id = ?
                """,
                (assistant_content, timestamp, turn_id),
            )
            connection.commit()
        finally:
            connection.close()

        content = f"user: {row['user_content']}\nassistant: {assistant_content}"
        memory = self.upsert_memory_item(
            layer="conversation",
            kind="conversation",
            domain="conversation",
            topic="turn",
            concept=turn_id,
            content=content,
            confidence=1.0,
            score=1.0,
            metadata={"turnId": turn_id},
            now=now,
        )
        return {"turnId": turn_id, "memoryId": memory["memoryId"]}

    def get_conversation_turn(self, turn_id: str) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM conversation_turns WHERE id = ?",
                (turn_id,),
            ).fetchone()
        finally:
            connection.close()
        if not row:
            return None
        item = dict(row)
        item["metadata"] = self._json_loads(item.pop("metadata_json"))
        return item

    def upsert_embedding(
        self,
        memory_id: str,
        embedding: list[float],
        *,
        model: str,
        content_hash: str,
        now: datetime | None = None,
    ) -> None:
        now = now or datetime.now(timezone.utc)
        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT INTO memory_vectors (
                  memory_id, embedding_json, embedding_model, content_hash, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(memory_id) DO UPDATE SET
                  embedding_json = excluded.embedding_json,
                  embedding_model = excluded.embedding_model,
                  content_hash = excluded.content_hash,
                  updated_at = excluded.updated_at
                """,
                (
                    memory_id,
                    self._json_dumps({"embedding": embedding}),
                    model,
                    content_hash,
                    now.isoformat(),
                ),
            )
            connection.commit()
        finally:
            connection.close()

    def embedding_needs_update(self, memory_id: str, content_hash: str) -> bool:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT content_hash FROM memory_vectors WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        finally:
            connection.close()
        return not row or row["content_hash"] != content_hash

    def search_vectors(
        self,
        query_embedding: list[float],
        sources: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        source_set = sources or ["profile", "note", "conversation", "summary"]
        placeholders = ",".join("?" for _ in source_set)
        sql = f"""
            SELECT memory_items.*, memory_vectors.embedding_json
            FROM memory_vectors
            JOIN memory_items ON memory_items.id = memory_vectors.memory_id
            WHERE memory_items.status = 'active'
              AND memory_items.layer IN ({placeholders})
        """

        connection = self._connect()
        try:
            rows = connection.execute(sql, source_set).fetchall()
        finally:
            connection.close()

        scored = []
        query_vector = np.array(query_embedding, dtype=float)
        for row in rows:
            item = self._row_to_dict(row)
            vector = np.array(
                self._json_loads(row["embedding_json"])["embedding"],
                dtype=float,
            )
            score = self._cosine_similarity(query_vector, vector)
            scored.append(
                {
                    "source": item["layer"],
                    "memoryId": item["id"],
                    "content": item["content"],
                    "score": item["score"],
                    "vectorScore": score,
                }
            )

        return sorted(scored, key=lambda item: item["vectorScore"], reverse=True)[:limit]

    def mark_memory_used(
        self,
        memory_ids: list[str],
        now: datetime | None = None,
    ) -> dict[str, list[str]]:
        now = now or datetime.now(timezone.utc)
        timestamp = now.isoformat()
        unique_ids = sorted(set(memory_ids))

        connection = self._connect()
        try:
            rows = connection.execute(
                f"SELECT id FROM memory_items WHERE id IN ({','.join('?' for _ in unique_ids)})",
                unique_ids,
            ).fetchall() if unique_ids else []
            updated = [row["id"] for row in rows]
            for memory_id in updated:
                connection.execute(
                    """
                    UPDATE memory_items
                    SET score = score + 1,
                        last_hit_at = ?,
                        last_decay_at = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (timestamp, timestamp, timestamp, memory_id),
                )
            connection.commit()
        finally:
            connection.close()
        return {"updated": updated}

    def archive_low_score_items(self, threshold: float = 0) -> dict[str, int]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT id FROM memory_items
                WHERE score <= ? AND status = 'active'
                """,
                (threshold,),
            ).fetchall()
            archived_ids = [row["id"] for row in rows]
            for memory_id in archived_ids:
                connection.execute(
                    "UPDATE memory_items SET status = 'archived' WHERE id = ?",
                    (memory_id,),
                )
                connection.execute(
                    "DELETE FROM memory_fts WHERE memory_id = ?",
                    (memory_id,),
                )
            connection.commit()
        finally:
            connection.close()
        return {"archived": len(archived_ids)}

    def search_bm25(
        self,
        query: str,
        sources: list[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        query_tokens = tokenize_for_search(query)
        if not query_tokens:
            return []
        fts_query = " OR ".join(query_tokens)

        source_set = sources or ["profile", "note", "conversation", "summary"]
        placeholders = ",".join("?" for _ in source_set)
        sql = f"""
            SELECT
              memory_items.*,
              bm25(memory_fts) AS bm25_rank
            FROM memory_fts
            JOIN memory_items ON memory_items.id = memory_fts.memory_id
            WHERE memory_fts MATCH ?
              AND memory_items.status = 'active'
              AND memory_items.layer IN ({placeholders})
            ORDER BY bm25_rank
            LIMIT ?
        """
        params = [fts_query, *source_set, limit]

        connection = self._connect()
        try:
            rows = connection.execute(sql, params).fetchall()
        finally:
            connection.close()

        results = []
        for rank, row in enumerate(rows, start=1):
            item = self._row_to_dict(row)
            results.append(
                {
                    "source": item["layer"],
                    "memoryId": item["id"],
                    "content": item["content"],
                    "score": item["score"],
                    "bm25Rank": rank,
                    "bm25Score": item["bm25_rank"],
                }
            )
        return results

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["metadata"] = self._json_loads(item.pop("metadata_json"))
        return item

    def _sync_fts(
        self,
        connection: sqlite3.Connection,
        *,
        memory_id: str,
        layer: str,
        kind: str,
        domain: str | None,
        topic: str | None,
        concept: str | None,
        content: str,
    ) -> None:
        connection.execute(
            "DELETE FROM memory_fts WHERE memory_id = ?",
            (memory_id,),
        )
        if layer in {"core", "archive"}:
            return

        search_text = normalize_search_text(
            " ".join(
                part
                for part in [layer, kind, domain, topic, concept, content]
                if part
            )
        )
        connection.execute(
            """
            INSERT INTO memory_fts(memory_id, layer, kind, search_text)
            VALUES (?, ?, ?, ?)
            """,
            (memory_id, layer, kind, search_text),
        )

    def _build_dedupe_key(
        self,
        kind: str,
        domain: str | None,
        topic: str | None,
        concept: str | None,
    ) -> str:
        required = {
            "kind": kind,
            "domain": domain,
            "topic": topic,
            "concept": concept,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(f"Missing dedupe key parts: {', '.join(missing)}")
        return ":".join(self._slug(str(required[name])) for name in required)

    def _memory_id(
        self,
        kind: str,
        domain: str | None,
        topic: str | None,
        concept: str | None,
    ) -> str:
        return "_".join(
            self._slug(str(part)).replace("-", "_")
            for part in [kind, domain, topic, concept]
            if part
        )

    def _slug(self, value: str) -> str:
        normalized = value.strip().lower()
        normalized = normalized.replace("use effect", "useeffect")
        normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
        return normalized.strip("-")

    def _initial_score(self, kind: str) -> float:
        scores = {
            "preference": 5.0,
            "goal": 5.0,
            "weakness": 4.0,
            "progress": 3.0,
            "note": 2.0,
            "conversation": 1.0,
            "summary": 3.0,
        }
        return scores.get(kind, 2.0)

    def _cosine_similarity(self, left: np.ndarray, right: np.ndarray) -> float:
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        if denominator == 0:
            return 0.0
        return float(np.dot(left, right) / denominator)

    def _json_dumps(self, value: dict[str, Any]) -> str:
        import json

        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    def _json_loads(self, value: str) -> dict[str, Any]:
        import json

        return json.loads(value)
