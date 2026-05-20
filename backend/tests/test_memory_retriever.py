import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from app.memory.embedding import FakeEmbeddingProvider
from app.memory.retriever import MemoryRetriever
from app.memory.store import MemoryStore


class FailingEmbeddingProvider:
    async def embed(self, text: str) -> list[float]:
        raise RuntimeError("embedding unavailable")


class MemoryRetrieverTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.store.initialize()

    def tearDown(self):
        self.tmp.cleanup()

    async def test_retriever_returns_hybrid_results_with_debug_metadata(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        memory = self.store.upsert_memory_item(
            layer="profile",
            kind="weakness",
            domain="programming",
            topic="react",
            concept="useEffect dependencies",
            content="用户对 useEffect 依赖数组不稳定。",
            confidence=0.85,
            now=now,
        )
        provider = FakeEmbeddingProvider(dimensions=4)
        embedding = await provider.embed("profile weakness programming react useEffect dependencies 用户对 useEffect 依赖数组不稳定。")
        self.store.upsert_embedding(
            memory["memoryId"],
            embedding,
            model="fake",
            content_hash="hash",
            now=now,
        )

        retriever = MemoryRetriever(self.store, provider)
        results = await retriever.search("React useEffect 依赖数组", ["profile"], limit=5)

        self.assertEqual(results[0]["memoryId"], memory["memoryId"])
        self.assertIn("retrieval", results[0])
        self.assertIn("finalScore", results[0]["retrieval"])

    async def test_retriever_degrades_to_bm25_when_embedding_fails(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        memory = self.store.upsert_memory_item(
            layer="profile",
            kind="weakness",
            domain="programming",
            topic="react",
            concept="useEffect dependencies",
            content="用户对 useEffect 依赖数组不稳定。",
            confidence=0.85,
            now=now,
        )

        retriever = MemoryRetriever(self.store, FailingEmbeddingProvider())
        results = await retriever.search("React useEffect 依赖数组", ["profile"], limit=5)

        self.assertEqual(results[0]["memoryId"], memory["memoryId"])
        self.assertEqual(results[0]["retrieval"]["fallbackReason"], "embedding unavailable")


if __name__ == "__main__":
    unittest.main()
