import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.memory.embedding import EmbeddingProvider
from app.memory.retriever import MemoryRetriever
from app.memory.store import MemoryStore


class MemoryService:
    def __init__(
        self,
        memory_dir: Path,
        embedding_provider: EmbeddingProvider | None = None,
    ):
        self.memory_dir = memory_dir
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.store = MemoryStore(self.memory_dir / "memory.db")
        self.store.initialize()
        self.embedding_provider = embedding_provider
        self.retriever = MemoryRetriever(self.store, self.embedding_provider)

    def build_dedupe_key(self, parts: dict[str, str]) -> str:
        required = ["type", "domain", "topic", "concept"]
        missing = [key for key in required if not parts.get(key)]
        if missing:
            raise ValueError(f"Missing dedupe key parts: {', '.join(missing)}")
        return ":".join(self._slug(parts[key]) for key in required)

    def upsert_memory(
        self,
        memory: dict[str, Any],
        target_layer: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        now = now or datetime.now(timezone.utc)
        layer = target_layer or self._default_target_layer(memory["type"])
        result = self.store.upsert_memory_item(
            layer=layer,
            kind=memory["type"],
            domain=memory["domain"],
            topic=memory["topic"],
            concept=memory["concept"],
            content=memory["content"],
            confidence=memory["confidence"],
            score=memory.get("initialScore"),
            now=now,
        )
        result["events"] = [self._event_for_upsert(result["action"], layer)]
        if layer == "profile" and memory["type"] == "weakness":
            result["events"].append(
                {
                    "type": "review.scheduled",
                    "label": "已安排明日复习",
                    "priority": 1,
                }
            )
        return result

    async def search_memory(
        self,
        query: str,
        sources: list[str] | None = None,
        limit: int = 5,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        del now
        return await self.retriever.search(
            query,
            self._normalize_sources(sources or ["profile", "note", "conversation"]),
            limit=limit,
        )

    def mark_memory_used(
        self,
        memory_ids: list[str],
        now: datetime | None = None,
    ) -> dict[str, list[str]]:
        return self.store.mark_memory_used(memory_ids, now=now)

    def clean_memory(self) -> dict[str, int]:
        return self.store.archive_low_score_items()

    def get_context(self) -> dict[str, Any]:
        return {
            "core": self.store.get_core_memories(),
            "profile": {
                "goals": self.store.list_active_memory_items(["profile"], kinds=["goal"]),
                "progress": self.store.list_active_memory_items(["profile"], kinds=["progress"]),
                "weaknesses": self.store.list_active_memory_items(["profile"], kinds=["weakness"]),
            },
            "sessionSummary": "",
        }

    def append_user_message(self, content: str) -> dict[str, str]:
        return self.store.create_conversation_turn(content)

    def complete_assistant_message(self, turn_id: str, content: str) -> dict[str, str]:
        return self.store.complete_conversation_turn(turn_id, content)

    async def index_memory_embedding(self, memory_id: str) -> dict[str, Any]:
        if not self.embedding_provider:
            return {"indexed": False, "reason": "embedding_provider_disabled"}

        item = self.store.get_memory_item(memory_id)
        if not item:
            raise ValueError(f"Memory item not found: {memory_id}")
        if item["layer"] in {"core", "archive"}:
            return {"indexed": False, "reason": "layer_not_vector_indexed"}

        text = self._embedding_text(item)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not self.store.embedding_needs_update(memory_id, content_hash):
            return {"indexed": False, "reason": "embedding_is_fresh"}

        embedding = await self.embedding_provider.embed(text)
        self.store.upsert_embedding(
            memory_id,
            embedding,
            model=getattr(
                self.embedding_provider,
                "model",
                self.embedding_provider.__class__.__name__,
            ),
            content_hash=content_hash,
        )
        return {"indexed": True, "memoryId": memory_id}

    def _default_target_layer(self, memory_type: str) -> str:
        if memory_type == "preference":
            return "core"
        if memory_type in {"goal", "progress", "weakness"}:
            return "profile"
        return "note"

    def _normalize_sources(self, sources: list[str]) -> list[str]:
        mapping = {
            "notes": "note",
            "conversations": "conversation",
        }
        return [mapping.get(source, source) for source in sources]

    def _event_for_upsert(self, action: str, layer: str) -> dict[str, Any]:
        labels = {
            "core": {
                "created": ("core.created", "已写入核心记忆"),
                "merged": ("core.merged", "已合并核心记忆"),
            },
            "profile": {
                "created": ("profile.created", "已写入学习画像"),
                "merged": ("profile.merged", "已合并学习画像"),
            },
            "note": {
                "created": ("note.created", "已写入主题笔记"),
                "merged": ("note.merged", "已合并重复记忆"),
            },
        }
        event_type, label = labels.get(layer, labels["note"])[action]
        return {"type": event_type, "label": label, "priority": 1 if layer == "core" else 2}

    def _embedding_text(self, item: dict[str, Any]) -> str:
        parts = [
            f"layer: {item['layer']}",
            f"type: {item['kind']}",
            f"domain: {item.get('domain') or ''}",
            f"topic: {item.get('topic') or ''}",
            f"concept: {item.get('concept') or ''}",
            f"content: {item['content']}",
        ]
        return "\n".join(parts)

    def _slug(self, value: str) -> str:
        normalized = value.strip().lower()
        normalized = normalized.replace("use effect", "useeffect")
        normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
        return normalized.strip("-")
