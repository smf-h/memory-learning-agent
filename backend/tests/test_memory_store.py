import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from app.memory.store import MemoryStore


class MemoryStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "memory.db"

    def tearDown(self):
        self.tmp.cleanup()

    def test_initializes_sqlite_schema_with_fts5(self):
        store = MemoryStore(self.db_path)
        store.initialize()

        connection = sqlite3.connect(self.db_path)
        try:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type IN ('table', 'virtual')"
                )
            }

            self.assertIn("memory_items", tables)
            self.assertIn("conversation_turns", tables)
            self.assertIn("memory_fts", tables)
            self.assertIn("memory_vectors", tables)

            connection.execute(
                "INSERT INTO memory_fts(memory_id, layer, kind, search_text) VALUES (?, ?, ?, ?)",
                ("m1", "note", "note", "react useeffect dependencies"),
            )
            results = list(
                connection.execute(
                    "SELECT memory_id FROM memory_fts WHERE memory_fts MATCH ?",
                    ("useeffect",),
                )
            )
        finally:
            connection.close()

        self.assertEqual(results, [("m1",)])

    def test_upserts_core_profile_and_note_memory_items(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        store = MemoryStore(self.db_path)
        store.initialize()

        core = store.upsert_memory_item(
            layer="core",
            kind="preference",
            domain="learning",
            topic="style",
            concept="beginner friendly",
            content="用户偏好小白友好的详细解释。",
            confidence=0.95,
            now=now,
        )
        duplicate_core = store.upsert_memory_item(
            layer="core",
            kind="preference",
            domain="learning",
            topic="style",
            concept="beginner friendly",
            content="用户喜欢非常详细、适合初学者的解释。",
            confidence=0.95,
            now=now,
        )
        profile = store.upsert_memory_item(
            layer="profile",
            kind="weakness",
            domain="programming",
            topic="react",
            concept="useEffect dependencies",
            content="用户对 useEffect 依赖数组不稳定。",
            confidence=0.85,
            now=now,
        )
        note = store.upsert_memory_item(
            layer="note",
            kind="note",
            domain="programming",
            topic="javascript",
            concept="closure",
            content="用户今天复习了闭包示例。",
            confidence=0.8,
            now=now,
        )

        core_memories = store.get_core_memories()
        profile_item = store.get_memory_item(profile["memoryId"])
        note_item = store.get_memory_item(note["memoryId"])

        self.assertEqual(core["action"], "created")
        self.assertEqual(duplicate_core["action"], "merged")
        self.assertEqual(len(core_memories), 1)
        self.assertEqual(core_memories[0]["score"], 6)
        self.assertEqual(core_memories[0]["content"], "用户喜欢非常详细、适合初学者的解释。")
        self.assertEqual(profile_item["layer"], "profile")
        self.assertEqual(profile_item["kind"], "weakness")
        self.assertEqual(note_item["layer"], "note")
        self.assertEqual(note_item["kind"], "note")

    def test_bm25_search_ranks_specific_structured_memory_first(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        store = MemoryStore(self.db_path)
        store.initialize()
        store.upsert_memory_item(
            layer="profile",
            kind="weakness",
            domain="programming",
            topic="react",
            concept="component state",
            content="用户学习过 React 组件状态。",
            confidence=0.8,
            now=now,
        )
        expected = store.upsert_memory_item(
            layer="profile",
            kind="weakness",
            domain="programming",
            topic="react",
            concept="useEffect dependencies",
            content="用户对 useEffect 依赖数组不稳定。",
            confidence=0.85,
            now=now,
        )
        store.upsert_memory_item(
            layer="core",
            kind="preference",
            domain="learning",
            topic="style",
            concept="beginner friendly",
            content="用户偏好小白友好的详细解释。",
            confidence=0.95,
            now=now,
        )

        results = store.search_bm25("React useEffect 依赖数组", sources=["profile", "note"])

        self.assertGreaterEqual(len(results), 2)
        self.assertEqual(results[0]["memoryId"], expected["memoryId"])
        self.assertEqual(results[0]["source"], "profile")
        self.assertNotIn("preference_learning_style_beginner_friendly", [item["memoryId"] for item in results])

    def test_completed_conversation_turn_is_indexed_for_search(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        store = MemoryStore(self.db_path)
        store.initialize()

        turn = store.create_conversation_turn(
            "我上次问过 React hooks 依赖数组。",
            now=now,
        )
        store.complete_conversation_turn(
            turn["turnId"],
            "你当时卡在 useEffect 的依赖数组。",
            now=now,
        )

        results = store.search_bm25("hooks 依赖数组", sources=["conversation"])
        turn_row = store.get_conversation_turn(turn["turnId"])

        self.assertEqual(turn_row["assistant_content"], "你当时卡在 useEffect 的依赖数组。")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source"], "conversation")
        self.assertIn("React hooks", results[0]["content"])

    def test_vector_search_returns_nearest_memory(self):
        now = datetime(2026, 4, 30, 9, 30, tzinfo=timezone.utc)
        store = MemoryStore(self.db_path)
        store.initialize()
        react = store.upsert_memory_item(
            layer="profile",
            kind="weakness",
            domain="programming",
            topic="react",
            concept="useEffect dependencies",
            content="用户对 useEffect 依赖数组不稳定。",
            confidence=0.85,
            now=now,
        )
        closure = store.upsert_memory_item(
            layer="note",
            kind="note",
            domain="programming",
            topic="javascript",
            concept="closure",
            content="用户今天复习了闭包示例。",
            confidence=0.8,
            now=now,
        )
        store.upsert_embedding(
            react["memoryId"],
            [1.0, 0.0, 0.0],
            model="fake",
            content_hash="react-hash",
            now=now,
        )
        store.upsert_embedding(
            closure["memoryId"],
            [0.0, 1.0, 0.0],
            model="fake",
            content_hash="closure-hash",
            now=now,
        )

        results = store.search_vectors([0.9, 0.1, 0.0], sources=["profile", "note"])

        self.assertEqual(results[0]["memoryId"], react["memoryId"])
        self.assertGreater(results[0]["vectorScore"], results[1]["vectorScore"])
        self.assertFalse(store.embedding_needs_update(react["memoryId"], "react-hash"))
        self.assertTrue(store.embedding_needs_update(react["memoryId"], "new-hash"))


if __name__ == "__main__":
    unittest.main()
