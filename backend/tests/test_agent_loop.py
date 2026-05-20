import tempfile
import unittest
from pathlib import Path

from app.agent.graph import build_learning_graph
from app.memory.service import MemoryService
from app.model_provider import FakeModelProvider


class HallucinatedUsedMemoryProvider(FakeModelProvider):
    async def plan_reply_step(self, message: str, context: dict, tool_results: list[dict]) -> dict:
        if not tool_results:
            return {
                "action": "searchMemory",
                "query": "薄弱点 weakness",
                "sources": ["profile", "notes"],
            }
        return {
            "action": "final",
            "reply": "我引用了不存在的记忆。",
            "usedMemoryIds": ["memory_that_was_not_recalled"],
        }


class InvalidPlanProvider(FakeModelProvider):
    async def plan_reply_step(self, message: str, context: dict, tool_results: list[dict]) -> dict:
        return {"action": "deleteEverything"}


class AgentLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_fake_provider_rewrites_history_question_for_structured_search(self):
        provider = FakeModelProvider()

        step = await provider.plan_reply_step(
            "我 hooks 第二个参数哪里弱？",
            {},
            [],
        )

        self.assertEqual(step["action"], "searchMemory")
        self.assertIn("react", step["query"].lower())
        self.assertIn("useeffect", step["query"].lower())
        self.assertIn("依赖数组", step["query"])

    async def test_agent_searches_memory_before_answering_history_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory_dir = Path(tmp) / ".memory"
            service = MemoryService(memory_dir)
            service.upsert_memory(
                {
                    "type": "weakness",
                    "domain": "programming",
                    "topic": "javascript",
                    "concept": "closure scope chain",
                    "content": "用户对 JavaScript 闭包和作用域链区分不清。",
                    "confidence": 0.85,
                }
            )

            graph = build_learning_graph(memory_dir, FakeModelProvider())
            state = await graph.ainvoke(
                {"user_message": "我现在有哪些薄弱点？", "events": []}
            )

            self.assertIn("闭包", state["reply"])
            self.assertIn("searchMemory", state["used_tools"])
            self.assertIn(
                "weakness_programming_javascript_closure_scope_chain",
                state["used_memory_ids"],
            )
            self.assertIn("已检索记忆", [event["label"] for event in state["events"]])

            item = service.store.get_memory_item(
                "weakness_programming_javascript_closure_scope_chain"
            )
            self.assertEqual(item["score"], 5)

    async def test_agent_rejects_used_memory_ids_that_were_not_recalled(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory_dir = Path(tmp) / ".memory"
            service = MemoryService(memory_dir)
            service.upsert_memory(
                {
                    "type": "weakness",
                    "domain": "programming",
                    "topic": "javascript",
                    "concept": "closure scope chain",
                    "content": "用户对 JavaScript 闭包和作用域链区分不清。",
                    "confidence": 0.85,
                }
            )

            graph = build_learning_graph(memory_dir, HallucinatedUsedMemoryProvider())

            with self.assertRaises(ValueError):
                await graph.ainvoke({"user_message": "我现在有哪些薄弱点？", "events": []})

    async def test_agent_rejects_invalid_model_plan_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            graph = build_learning_graph(
                Path(tmp) / ".memory",
                InvalidPlanProvider(),
            )

            with self.assertRaises(ValueError):
                await graph.ainvoke({"user_message": "随便聊聊", "events": []})


if __name__ == "__main__":
    unittest.main()
