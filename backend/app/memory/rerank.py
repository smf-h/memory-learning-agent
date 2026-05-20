from copy import deepcopy
from typing import Any


RRF_K = 60
MEMORY_SCORE_WEIGHT = 0.05
MAX_MEMORY_SCORE = 5.0

SOURCE_WEIGHTS = {
    "profile": 1.3,
    "note": 1.0,
    "conversation": 0.6,
    "summary": 0.9,
}


def rrf_rerank(
    result_sets: dict[str, list[dict[str, Any]]],
    top_k: int,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}

    for result_set_name, results in result_sets.items():
        for rank, item in enumerate(results, start=1):
            memory_id = item["memoryId"]
            if memory_id not in merged:
                merged[memory_id] = deepcopy(item)
                merged[memory_id]["retrieval"] = {
                    "rrfScore": 0.0,
                    "sourceWeight": source_weight_for(item["source"]),
                    "normalizedMemoryScore": normalized_memory_score(item.get("score", 0)),
                }

            merged[memory_id]["retrieval"][f"{result_set_name}Rank"] = rank
            merged[memory_id]["retrieval"]["rrfScore"] += 1 / (RRF_K + rank)

    for item in merged.values():
        retrieval = item["retrieval"]
        retrieval["finalScore"] = (
            retrieval["rrfScore"] * retrieval["sourceWeight"]
            + MEMORY_SCORE_WEIGHT * retrieval["normalizedMemoryScore"]
        )

    return sorted(
        merged.values(),
        key=lambda item: item["retrieval"]["finalScore"],
        reverse=True,
    )[:top_k]


def source_weight_for(source: str) -> float:
    return SOURCE_WEIGHTS.get(source, 1.0)


def normalized_memory_score(score: float) -> float:
    return max(0.0, min(float(score), MAX_MEMORY_SCORE)) / MAX_MEMORY_SCORE
