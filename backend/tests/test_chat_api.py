import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.memory.store import MemoryStore


class ChatApiTest(unittest.TestCase):
    def test_chat_records_learning_weakness_and_returns_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory_dir = Path(tmp) / ".memory"
            app = create_app(memory_dir=memory_dir, use_fake_model=True)
            client = TestClient(app)

            response = client.post(
                "/api/chat",
                json={"message": "我今天学了 JavaScript 闭包，但作用域链还是分不清。"},
            )

            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertIn("作用域链", body["reply"])
            self.assertIn("已更新学习画像", [event["label"] for event in body["events"]])
            self.assertIn("已安排明日复习", [event["label"] for event in body["events"]])

            store = MemoryStore(memory_dir / "memory.db")
            item = store.get_memory_item("weakness_programming_javascript_closure_scope_chain")
            self.assertEqual(item["layer"], "profile")
            self.assertEqual(item["topic"], "javascript")

    def test_chat_uses_model_evaluator_for_non_hardcoded_learning_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory_dir = Path(tmp) / ".memory"
            app = create_app(memory_dir=memory_dir, use_fake_model=True)
            client = TestClient(app)

            response = client.post(
                "/api/chat",
                json={"message": "我今天背了 50 个单词，但 still 和 yet 还是分不清。"},
            )

            self.assertEqual(response.status_code, 200)
            store = MemoryStore(memory_dir / "memory.db")
            item = store.get_memory_item("weakness_english_vocabulary_still_yet")
            self.assertEqual(item["domain"], "english")
            self.assertEqual(item["concept"], "still yet")


if __name__ == "__main__":
    unittest.main()
