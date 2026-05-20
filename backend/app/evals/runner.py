import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from app.agent.graph import build_learning_graph
from app.model_provider import ModelProvider


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid eval JSONL at line {line_number}") from error
    return cases


def compute_metrics(
    expected_memory_ids: list[str],
    retrieved_memory_ids: list[str],
) -> dict[str, float]:
    if not expected_memory_ids:
        return {"recallAtK": 1.0, "mrr": 0.0}

    expected = set(expected_memory_ids)
    recall = 1.0 if expected.intersection(retrieved_memory_ids) else 0.0
    reciprocal_rank = 0.0
    for index, memory_id in enumerate(retrieved_memory_ids, start=1):
        if memory_id in expected:
            reciprocal_rank = 1 / index
            break
    return {"recallAtK": recall, "mrr": reciprocal_rank}


async def run_cases(
    cases: list[dict[str, Any]],
    model_provider: ModelProvider,
) -> list[dict[str, Any]]:
    results = []
    for case in cases:
        with tempfile.TemporaryDirectory() as tmp:
            graph = build_learning_graph(Path(tmp) / ".memory", model_provider)
            for message in case.get("setupMessages", []):
                await graph.ainvoke({"user_message": message, "events": []})
            state = await graph.ainvoke({"user_message": case["query"], "events": []})
            retrieved_memory_ids = [
                item["memoryId"]
                for result in state.get("tool_results", [])
                for item in result.get("results", [])
            ]
            metrics = compute_metrics(
                case.get("expectedMemoryIds", []),
                retrieved_memory_ids,
            )
            results.append(
                {
                    "caseId": case["id"],
                    "retrievedMemoryIds": retrieved_memory_ids,
                    "usedMemoryIds": state.get("used_memory_ids", []),
                    "metrics": metrics,
                    "reply": state.get("reply", ""),
                }
            )
    return results


async def _main() -> None:
    from app.model_provider import FakeModelProvider

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    args = parser.parse_args()
    results = await run_cases(load_cases(Path(args.cases)), FakeModelProvider())
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import asyncio

    asyncio.run(_main())
