import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.memory.embedding import FakeEmbeddingProvider
from app.memory.service import MemoryService


class MemoryServiceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory_dir = Path(self.tmp.name) / ".memory"
        self.service = MemoryService(self.memory_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_generates_stable_dedupe_key_from_structured_parts(self):
        key = self.service.build_dedupe_key(
            {
                "type": "weakness",
                "domain": "Programming",
                "topic": "JavaScript",
                "concept": "Closure Scope Chain",
            }
        )

        self.assertEqual(key, "weakness:programming:javascript:closure-scope-chain")

    def test_upsert_routes_preference_to_core_memory(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)

        result = self.service.upsert_memory(
            {
                "type": "preference",
                "domain": "learning",
                "topic": "explanation",
                "concept": "beginner friendly",
                "content": "用户偏好小白友好的详细解释。",
                "confidence": 0.95,
            },
            target_layer="core",
            now=now,
        )
        context = self.service.get_context()

        self.assertEqual(result["memoryLayer"], "core")
        self.assertEqual(result["events"][0]["type"], "core.created")
        self.assertEqual(context["core"][0]["content"], "用户偏好小白友好的详细解释。")

    async def test_upsert_profile_memory_is_searchable(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        result = self.service.upsert_memory(
            {
                "type": "weakness",
                "domain": "programming",
                "topic": "react",
                "concept": "useEffect dependencies",
                "content": "用户对 useEffect 依赖数组不稳定。",
                "confidence": 0.85,
            },
            target_layer="profile",
            now=now,
        )

        results = await self.service.search_memory(
            "React useEffect 依赖数组",
            sources=["profile"],
        )

        self.assertEqual(result["memoryLayer"], "profile")
        self.assertEqual(results[0]["memoryId"], result["memoryId"])
        self.assertIn("retrieval", results[0])

    async def test_index_memory_embedding_populates_vector_table(self):
        provider = FakeEmbeddingProvider(dimensions=4)
        service = MemoryService(self.memory_dir, embedding_provider=provider)
        result = service.upsert_memory(
            {
                "type": "note",
                "domain": "programming",
                "topic": "sqlite",
                "concept": "fts5 bm25",
                "content": "SQLite FTS5 can provide BM25 keyword retrieval.",
                "confidence": 0.9,
            },
            target_layer="note",
        )

        indexed = await service.index_memory_embedding(result["memoryId"])
        item = service.store.get_memory_item(result["memoryId"])
        query_embedding = await provider.embed(service._embedding_text(item))
        vector_results = service.store.search_vectors(query_embedding, sources=["note"])

        self.assertTrue(indexed["indexed"])
        self.assertEqual(vector_results[0]["memoryId"], result["memoryId"])

    async def test_completed_conversation_is_searchable(self):
        turn = self.service.append_user_message("我昨天问过 React hooks 依赖数组。")
        self.service.complete_assistant_message(
            turn["turnId"],
            "你当时卡在 useEffect 的依赖。",
        )

        results = await self.service.search_memory("hooks", sources=["conversation"])

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "conversation")
        self.assertIn("React hooks", results[0]["content"])

    def test_mark_memory_used_refreshes_last_hit_and_increases_score(self):
        last_used_at = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        now = last_used_at + timedelta(hours=2)
        result = self.service.upsert_memory(
            {
                "type": "weakness",
                "domain": "programming",
                "topic": "javascript",
                "concept": "closure scope chain",
                "content": "用户对 JavaScript 闭包和作用域链区分不清。",
                "confidence": 0.85,
            },
            target_layer="profile",
            now=last_used_at,
        )

        used = self.service.mark_memory_used([result["memoryId"]], now=now)
        item = self.service.store.get_memory_item(result["memoryId"])

        self.assertEqual(used["updated"], [result["memoryId"]])
        self.assertEqual(item["score"], 5)
        self.assertEqual(item["last_hit_at"], now.isoformat())

    def test_clean_memory_archives_low_score_items(self):
        result = self.service.upsert_memory(
            {
                "type": "note",
                "domain": "general",
                "topic": "old-topic",
                "concept": "old detail",
                "content": "一条已经不活跃的旧学习笔记。",
                "confidence": 0.8,
                "initialScore": 0,
            },
            target_layer="note",
        )

        cleaned = self.service.clean_memory()
        item = self.service.store.get_memory_item(result["memoryId"])

        self.assertEqual(cleaned["archived"], 1)
        self.assertEqual(item["status"], "archived")


if __name__ == "__main__":
    unittest.main()
