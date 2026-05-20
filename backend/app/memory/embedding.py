import hashlib
import os
import random
from typing import Protocol

import httpx


class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]:
        ...


class FakeEmbeddingProvider:
    def __init__(self, dimensions: int = 8):
        self.dimensions = dimensions

    async def embed(self, text: str) -> list[float]:
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(seed)
        return [rng.uniform(-1.0, 1.0) for _ in range(self.dimensions)]


class AlibabaCompatibleEmbeddingProvider:
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        if not self.base_url or not self.api_key or not self.model:
            raise ValueError("base_url, api_key and model are required")

    async def embed(self, text: str) -> list[float]:
        payload = {"model": self.model, "input": text}
        async with httpx.AsyncClient(timeout=60) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
            )
            response.raise_for_status()
            return self.parse_embedding_response(response.json())

    def parse_embedding_response(self, data: dict) -> list[float]:
        embeddings = data.get("data")
        if not isinstance(embeddings, list) or not embeddings:
            raise ValueError("Embedding response must include non-empty data list")

        embedding = embeddings[0].get("embedding") if isinstance(embeddings[0], dict) else None
        if not isinstance(embedding, list) or not embedding:
            raise ValueError("Embedding response data[0].embedding must be a non-empty list")

        return [float(value) for value in embedding]


def get_embedding_provider_from_env() -> AlibabaCompatibleEmbeddingProvider | None:
    base_url = os.getenv("EMBEDDING_BASE_URL")
    api_key = os.getenv("EMBEDDING_API_KEY")
    model = os.getenv("EMBEDDING_MODEL")
    if not base_url or not api_key or not model:
        return None
    return AlibabaCompatibleEmbeddingProvider(base_url, api_key, model)
