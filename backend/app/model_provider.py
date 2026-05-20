import json
import os
from typing import Protocol

import httpx


class ModelProvider(Protocol):
    async def plan_reply_step(
        self, message: str, context: dict, tool_results: list[dict]
    ) -> dict:
        ...

    async def generate_reply(self, message: str, context: dict) -> str:
        ...

    async def evaluate_memory(self, message: str) -> dict:
        ...


class FakeModelProvider:
    async def plan_reply_step(
        self, message: str, context: dict, tool_results: list[dict]
    ) -> dict:
        if ("hooks" in message.lower() or "第二个参数" in message) and not tool_results:
            return {
                "action": "searchMemory",
                "query": "react useEffect dependencies hooks 依赖数组 第二个参数 薄弱点 weakness",
                "sources": ["profile", "notes"],
            }
        if ("薄弱点" in message or "哪里弱" in message) and not tool_results:
            return {
                "action": "searchMemory",
                "query": "薄弱点 weakness 学习画像 profile 主题笔记 notes",
                "sources": ["profile", "notes"],
            }
        if tool_results:
            memories = tool_results[-1].get("results", [])
            if memories:
                joined = "；".join(item["content"] for item in memories)
                return {
                    "action": "final",
                    "reply": f"你目前记录到的薄弱点是：{joined}",
                    "usedMemoryIds": [item["memoryId"] for item in memories],
                }
        return {"action": "final", "reply": await self.generate_reply(message, context)}

    async def generate_reply(self, message: str, context: dict) -> str:
        if "作用域链" in message:
            return "我已记录你对 JavaScript 闭包和作用域链还不稳定，建议明天复习变量查找顺序。"
        return "我会根据你的学习记录继续更新学习画像和复习建议。"

    async def evaluate_memory(self, message: str) -> dict:
        if "useEffect" in message and "依赖数组" in message:
            return {
                "should_remember": True,
                "targetLayer": "profile",
                "memory": {
                    "type": "weakness",
                    "domain": "programming",
                    "topic": "react",
                    "concept": "useEffect dependencies",
                    "content": "用户对 useEffect 依赖数组不稳定。",
                    "confidence": 0.85,
                },
            }
        if "still" in message and "yet" in message:
            return {
                "should_remember": True,
                "targetLayer": "profile",
                "memory": {
                    "type": "weakness",
                    "domain": "english",
                    "topic": "vocabulary",
                    "concept": "still yet",
                    "content": "用户对 still 和 yet 的用法区分不清。",
                    "confidence": 0.85,
                },
            }
        if "高数" in message and "极限" in message:
            return {
                "should_remember": True,
                "targetLayer": "profile",
                "memory": {
                    "type": "goal",
                    "domain": "math",
                    "topic": "calculus",
                    "concept": "limits",
                    "content": "用户目标是在两个月内学完高数极限。",
                    "confidence": 0.9,
                },
            }
        return {"should_remember": False, "memory": None}


class OpenAICompatibleProvider:
    def __init__(self):
        self.base_url = os.getenv("AI_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("AI_API_KEY", "")
        self.model = os.getenv("AI_MODEL", "")
        if not self.base_url or not self.api_key or not self.model:
            raise RuntimeError("AI_BASE_URL, AI_API_KEY and AI_MODEL are required")

    async def plan_reply_step(
        self, message: str, context: dict, tool_results: list[dict]
    ) -> dict:
        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是学习助手的回答规划器。只输出 JSON。"
                        "如果用户问题需要历史学习状态，输出 "
                        '{"action":"searchMemory","query":string,"sources":["profile","notes","conversations"]}。'
                        "searchMemory 的 query 不要简单照抄用户原话；"
                        "请改写成适合检索结构化学习记忆的关键词串，"
                        "包含用户原话关键词、可能对应的标准概念名、中文和英文技术术语。"
                        "不要加入没有根据的新主题。"
                        "如果已有足够信息，输出 "
                        '{"action":"final","reply":string,"usedMemoryIds":[string]}。'
                        "usedMemoryIds 只能填写最终回答实际采用过的工具结果 memoryId；"
                        "如果没有采用任何记忆，填写空数组。"
                        "最多请求一次最相关的检索。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"基础上下文：{context}\n"
                        f"工具结果：{tool_results}\n"
                        f"用户问题：{message}"
                    ),
                },
            ],
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return json.loads(data["choices"][0]["message"]["content"])

    async def generate_reply(self, message: str, context: dict) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是一个中文学习管家。根据用户学习记录回答，"
                        "必要时参考提供的记忆上下文。"
                    ),
                },
                {
                    "role": "user",
                    "content": f"上下文：{context}\n\n用户：{message}",
                },
            ],
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]

    async def evaluate_memory(self, message: str) -> dict:
        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是学习助手的记忆评估器。只输出 JSON。"
                        "判断用户消息是否值得长期记忆，并抽取结构化字段。"
                        "字段格式："
                        '{"should_remember": boolean,'
                        '"targetLayer":"core|profile|note",'
                        '"memory": null 或 '
                        '{"type":"preference|goal|weakness|progress|note",'
                        '"domain":string,"topic":string,"concept":string,'
                        '"content":string,"confidence":number}}。'
                        "稳定长期偏好或关键背景进 core；学习目标、进度、薄弱点进 profile；"
                        "具体学习记录和详细事实进 note。"
                        "只有用户明确表达的目标、偏好、进度、薄弱点才记忆。"
                        "不要保存模型猜测。"
                    ),
                },
                {"role": "user", "content": message},
            ],
        }
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
