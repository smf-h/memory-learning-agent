import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.graph import build_learning_graph
from app.config import load_environment
from app.memory.embedding import get_embedding_provider_from_env
from app.model_provider import FakeModelProvider, OpenAICompatibleProvider
from app.schemas import ChatRequest, ChatResponse


def create_app(
    memory_dir: Path | None = None,
    use_fake_model: bool = False,
) -> FastAPI:
    load_environment()

    app = FastAPI(title="Memory Learning Agent")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    project_root = Path(__file__).resolve().parents[2]
    resolved_memory_dir = memory_dir or project_root / ".memory"
    has_model_env = all(
        os.getenv(name) for name in ["AI_BASE_URL", "AI_API_KEY", "AI_MODEL"]
    )
    model_provider = (
        FakeModelProvider()
        if use_fake_model or not has_model_env
        else OpenAICompatibleProvider()
    )
    graph = build_learning_graph(
        resolved_memory_dir,
        model_provider,
        embedding_provider=get_embedding_provider_from_env(),
    )

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest):
        state = await graph.ainvoke(
            {"user_message": request.message, "events": []}
        )
        visible_events = sorted(
            state.get("events", []), key=lambda event: event["priority"]
        )[:3]
        return {"reply": state["reply"], "events": visible_events}

    @app.get("/api/health")
    async def health():
        return {"ok": True}

    return app


app = create_app()
