from typing import Any

from app.schemas import MemoryEvaluation
from app.model_provider import ModelProvider


class MemoryEvaluator:
    def __init__(self, model_provider: ModelProvider | None = None):
        self.model_provider = model_provider

    async def evaluate(self, message: str) -> dict[str, Any]:
        if self.model_provider:
            model_result = await self.model_provider.evaluate_memory(message)
            normalized = self._normalize_model_result(model_result)
            if normalized["should_remember"]:
                return normalized

        return self._evaluate_with_rules(message)

    def _evaluate_with_rules(self, message: str) -> dict[str, Any]:
        if "作用域链" in message and ("分不清" in message or "不懂" in message):
            return {
                "should_remember": True,
                "targetLayer": "profile",
                "memory": {
                    "type": "weakness",
                    "domain": "programming",
                    "topic": "javascript",
                    "concept": "closure scope chain",
                    "content": "用户对 JavaScript 闭包和作用域链区分不清。",
                    "confidence": 0.85,
                },
            }

        if "每天" in message and "小时" in message:
            return {
                "should_remember": True,
                "targetLayer": "core",
                "memory": {
                    "type": "preference",
                    "domain": "learning",
                    "topic": "schedule",
                    "concept": "daily study time",
                    "content": message,
                    "confidence": 0.95,
                },
            }

        return {"should_remember": False, "memory": None}

    def _normalize_model_result(self, result: dict[str, Any]) -> dict[str, Any]:
        evaluation = MemoryEvaluation.model_validate(result).model_dump(
            by_alias=True
        )
        if not evaluation["should_remember"]:
            if evaluation.get("memory") is not None:
                raise ValueError("memory must be null when should_remember is false")
            return evaluation

        memory = evaluation.get("memory")
        if not isinstance(memory, dict):
            raise ValueError("memory is required when should_remember is true")

        required = ["type", "domain", "topic", "concept", "content", "confidence"]
        missing = [field for field in required if not memory.get(field)]
        if missing:
            raise ValueError(f"Missing memory fields: {', '.join(missing)}")

        if not evaluation.get("targetLayer"):
            evaluation["targetLayer"] = self._default_target_layer(memory["type"])

        return evaluation

    def _default_target_layer(self, memory_type: str) -> str:
        if memory_type == "preference":
            return "core"
        if memory_type in {"goal", "progress", "weakness"}:
            return "profile"
        return "note"
