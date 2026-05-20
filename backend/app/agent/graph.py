from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.memory.evaluator import MemoryEvaluator
from app.memory.embedding import EmbeddingProvider
from app.memory.service import MemoryService
from app.model_provider import ModelProvider
from app.observability.langfuse_client import get_langfuse_tracer
from app.schemas import AgentPlan


class LearningState(TypedDict, total=False):
    user_message: str
    context: dict[str, Any]
    reply: str
    agent_step: dict[str, Any]
    tool_results: list[dict[str, Any]]
    used_tools: list[str]
    used_memory_ids: list[str]
    turn_id: str
    loop_count: int
    evaluation: dict[str, Any]
    upsert_result: dict[str, Any]
    events: list[dict[str, Any]]


def build_learning_graph(
    memory_dir: Path,
    model_provider: ModelProvider,
    embedding_provider: EmbeddingProvider | None = None,
    tracer=None,
):
    memory = MemoryService(memory_dir, embedding_provider=embedding_provider)
    evaluator = MemoryEvaluator(model_provider)
    tracer = tracer or get_langfuse_tracer()

    async def append_user_message(state: LearningState) -> LearningState:
        with tracer.span("memory.append_user_message") as span:
            turn = memory.append_user_message(state["user_message"])
            state["turn_id"] = turn["turnId"]
            span.update(metadata={"turnId": turn["turnId"]})
        return state

    async def build_context(state: LearningState) -> LearningState:
        with tracer.span("memory.build_context") as span:
            state["context"] = memory.get_context()
            span.update(
                metadata={
                    "coreCount": len(state["context"]["core"]),
                    "weaknessCount": len(state["context"]["profile"]["weaknesses"]),
                }
            )
        return state

    async def generate_reply(state: LearningState) -> LearningState:
        with tracer.span("agent.plan_reply") as span:
            raw_step = await model_provider.plan_reply_step(
                state["user_message"],
                state["context"],
                state.get("tool_results", []),
            )
            state["agent_step"] = AgentPlan.model_validate(raw_step).model_dump(
                by_alias=True
            )
            span.update(metadata={"action": state["agent_step"].get("action")})
            if state["agent_step"].get("action") == "final":
                state["reply"] = state["agent_step"]["reply"]
                state["used_memory_ids"] = _validate_used_memory_ids(
                    state["agent_step"].get("usedMemoryIds", []),
                    state.get("tool_results", []),
                )
        return state

    async def search_memory(state: LearningState) -> LearningState:
        step = state["agent_step"]
        query = step.get("query", state["user_message"])
        sources = step.get("sources", ["profile", "notes", "conversations"])
        with tracer.span("tool.search_memory", {"query": query, "sources": sources}) as span:
            results = await memory.search_memory(query, sources)
            span.update(
                metadata={
                    "resultCount": len(results),
                    "memoryIds": [item["memoryId"] for item in results],
                }
            )
        state.setdefault("tool_results", []).append(
            {"tool": "searchMemory", "results": results}
        )
        state.setdefault("used_tools", []).append("searchMemory")
        state["loop_count"] = state.get("loop_count", 0) + 1
        state.setdefault("events", []).append(
            {"type": "memory.searched", "label": "已检索记忆", "priority": 3}
        )
        return state

    async def append_assistant_message(state: LearningState) -> LearningState:
        with tracer.span("memory.append_assistant_message") as span:
            conversation_result = memory.complete_assistant_message(
                state["turn_id"], state["reply"]
            )
            embedding_result = await memory.index_memory_embedding(
                conversation_result["memoryId"]
            )
            span.update(
                metadata={
                    "conversationMemory": conversation_result,
                    "embedding": embedding_result,
                }
            )
            used_memory_ids = state.get("used_memory_ids", [])
            if used_memory_ids:
                result = memory.mark_memory_used(used_memory_ids)
                if result["updated"]:
                    state.setdefault("events", []).append(
                        {
                            "type": "memory.used",
                            "label": "已强化本次采用的记忆",
                            "priority": 2,
                        }
                    )
        return state

    async def evaluate_memory(state: LearningState) -> LearningState:
        with tracer.span("memory.evaluate") as span:
            state["evaluation"] = await evaluator.evaluate(state["user_message"])
            span.update(
                metadata={
                    "shouldRemember": state["evaluation"].get("should_remember"),
                    "targetLayer": state["evaluation"].get("targetLayer"),
                }
            )
        return state

    async def upsert_memory(state: LearningState) -> LearningState:
        with tracer.span("memory.upsert") as span:
            evaluation = state["evaluation"]
            result = memory.upsert_memory(
                evaluation["memory"],
                target_layer=evaluation["targetLayer"],
            )
            embedding_result = await memory.index_memory_embedding(result["memoryId"])
            span.update(metadata={"upsert": result, "embedding": embedding_result})
            state["upsert_result"] = result
            state.setdefault("events", []).extend(result["events"])
            state["events"].append(
                {"type": "profile.updated", "label": "已更新学习画像", "priority": 1}
            )
        return state

    async def clean_memory(state: LearningState) -> LearningState:
        with tracer.span("memory.clean") as span:
            result = memory.clean_memory()
            span.update(metadata=result)
            if result["archived"]:
                state.setdefault("events", []).append(
                    {
                        "type": "memory.archived",
                        "label": f"已归档 {result['archived']} 条低价值记忆",
                        "priority": 2,
                    }
                )
        return state

    def should_upsert(state: LearningState) -> str:
        if state["evaluation"].get("should_remember"):
            return "upsert_memory"
        return "clean_memory"

    def route_agent_step(state: LearningState) -> str:
        if state.get("loop_count", 0) >= 3:
            state["reply"] = "我已经检索了相关记忆，会基于目前信息给出建议。"
            return "append_assistant_message"
        if state["agent_step"].get("action") == "searchMemory":
            return "search_memory"
        return "append_assistant_message"

    def _validate_used_memory_ids(
        proposed_ids: list[str],
        tool_results: list[dict[str, Any]],
    ) -> list[str]:
        recalled_ids = {
            item["memoryId"]
            for result in tool_results
            for item in result.get("results", [])
        }
        invalid_ids = sorted(set(proposed_ids) - recalled_ids)
        if invalid_ids:
            raise ValueError(
                "usedMemoryIds must come from this turn's recalled memories: "
                + ", ".join(invalid_ids)
            )
        return proposed_ids

    graph = StateGraph(LearningState)
    graph.add_node("append_user_message", append_user_message)
    graph.add_node("build_context", build_context)
    graph.add_node("generate_reply", generate_reply)
    graph.add_node("search_memory", search_memory)
    graph.add_node("append_assistant_message", append_assistant_message)
    graph.add_node("evaluate_memory", evaluate_memory)
    graph.add_node("upsert_memory", upsert_memory)
    graph.add_node("clean_memory", clean_memory)

    graph.set_entry_point("append_user_message")
    graph.add_edge("append_user_message", "build_context")
    graph.add_edge("build_context", "generate_reply")
    graph.add_conditional_edges(
        "generate_reply",
        route_agent_step,
        {
            "search_memory": "search_memory",
            "append_assistant_message": "append_assistant_message",
        },
    )
    graph.add_edge("search_memory", "generate_reply")
    graph.add_edge("append_assistant_message", "evaluate_memory")
    graph.add_conditional_edges(
        "evaluate_memory",
        should_upsert,
        {"upsert_memory": "upsert_memory", "clean_memory": "clean_memory"},
    )
    graph.add_edge("upsert_memory", "clean_memory")
    graph.add_edge("clean_memory", END)
    return graph.compile()
