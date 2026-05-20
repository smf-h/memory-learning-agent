import tempfile
import unittest
from pathlib import Path

from app.evals.runner import compute_metrics, load_cases, run_cases
from app.model_provider import FakeModelProvider


class EvalRunnerTest(unittest.IsolatedAsyncioTestCase):
    def test_compute_metrics(self):
        metrics = compute_metrics(
            expected_memory_ids=["m2"],
            retrieved_memory_ids=["m1", "m2", "m3"],
        )

        self.assertEqual(metrics["recallAtK"], 1.0)
        self.assertEqual(metrics["mrr"], 0.5)

    async def test_run_cases_outputs_local_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases_path = Path(tmp) / "cases.jsonl"
            cases_path.write_text(
                '{"id":"case1","setupMessages":["我今天学了 React useEffect，但依赖数组还是不清楚。"],'
                '"query":"我 hooks 第二个参数哪里弱？",'
                '"expectedMemoryIds":["weakness_programming_react_useeffect_dependencies"],'
                '"expectedLayer":"profile"}\n',
                encoding="utf-8",
            )

            cases = load_cases(cases_path)
            results = await run_cases(cases, FakeModelProvider())

        self.assertEqual(results[0]["caseId"], "case1")
        self.assertEqual(results[0]["metrics"]["recallAtK"], 1.0)


if __name__ == "__main__":
    unittest.main()
