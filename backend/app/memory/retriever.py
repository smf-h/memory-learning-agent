from app.memory.embedding import EmbeddingProvider
from app.memory.rerank import rrf_rerank
from app.memory.store import MemoryStore


class MemoryRetriever:
    def __init__(
        self,
        store: MemoryStore,
        embedding_provider: EmbeddingProvider | None = None,
    ):
        self.store = store
        self.embedding_provider = embedding_provider

    async def search(
        self,
        query: str,
        sources: list[str],
        limit: int = 5,
    ) -> list[dict]:
        bm25_results = self.store.search_bm25(query, sources=sources, limit=20)
        vector_results = []
        fallback_reason = None

        if self.embedding_provider:
            try:
                query_embedding = await self.embedding_provider.embed(query)
                vector_results = self.store.search_vectors(
                    query_embedding,
                    sources=sources,
                    limit=20,
                )
            except Exception as error:
                fallback_reason = str(error)

        ranked = rrf_rerank(
            {"bm25": bm25_results, "vector": vector_results},
            top_k=limit,
        )
        if fallback_reason:
            for item in ranked:
                item.setdefault("retrieval", {})["fallbackReason"] = fallback_reason
        return ranked
