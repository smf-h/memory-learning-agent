import unittest

from app.memory.evaluator import MemoryEvaluator
from app.model_provider import FakeModelProvider


class MemoryEvaluatorTest(unittest.IsolatedAsyncioTestCase):
    async def test_extracts_english_weakness_from_model_structured_output(self):
        evaluator = MemoryEvaluator(FakeModelProvider())

        result = await evaluator.evaluate("我今天背了 50 个单词，但 still 和 yet 还是分不清。")

        self.assertTrue(result["should_remember"])
        self.assertEqual(result["memory"]["type"], "weakness")
        self.assertEqual(result["memory"]["domain"], "english")
        self.assertEqual(result["memory"]["topic"], "vocabulary")
        self.assertEqual(result["memory"]["concept"], "still yet")
        self.assertEqual(result["targetLayer"], "profile")

    async def test_extracts_learning_goal_from_model_structured_output(self):
        evaluator = MemoryEvaluator(FakeModelProvider())

        result = await evaluator.evaluate("我想两个月内把高数极限学完。")

        self.assertTrue(result["should_remember"])
        self.assertEqual(result["memory"]["type"], "goal")
        self.assertEqual(result["memory"]["domain"], "math")
        self.assertEqual(result["memory"]["topic"], "calculus")
        self.assertEqual(result["memory"]["concept"], "limits")
        self.assertEqual(result["targetLayer"], "profile")

    async def test_routes_stable_learning_preference_to_core_layer(self):
        evaluator = MemoryEvaluator()

        result = await evaluator.evaluate("我喜欢每天学习 2 小时，而且希望解释尽量小白一点。")

        self.assertTrue(result["should_remember"])
        self.assertEqual(result["targetLayer"], "core")
        self.assertEqual(result["memory"]["type"], "preference")


if __name__ == "__main__":
    unittest.main()
