from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class AgentEvent(BaseModel):
    type: str
    label: str
    priority: int = Field(ge=1, le=3)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str
    events: list[AgentEvent]


class MemoryEvaluation(BaseModel):
    should_remember: bool
    target_layer: Literal["core", "profile", "note"] | None = Field(
        default=None,
        alias="targetLayer",
    )
    memory: dict | None = None

    model_config = ConfigDict(populate_by_name=True)


class AgentPlan(BaseModel):
    action: Literal["searchMemory", "final"]
    query: str | None = None
    sources: list[Literal["profile", "notes", "conversations"]] = Field(
        default_factory=lambda: ["profile", "notes", "conversations"]
    )
    reply: str | None = None
    used_memory_ids: list[str] = Field(default_factory=list, alias="usedMemoryIds")

    model_config = ConfigDict(populate_by_name=True)

    @model_validator(mode="after")
    def validate_action_payload(self):
        if self.action == "searchMemory" and not self.query:
            raise ValueError("searchMemory plan requires query")
        if self.action == "final" and not self.reply:
            raise ValueError("final plan requires reply")
        return self
