# SQLite Hybrid Memory Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace JSON-backed memory with SQLite primary storage, SQLite FTS5 BM25 retrieval, Alibaba embedding vector recall, RRF reranking, optional Langfuse tracing, and a basic memory evaluation harness.

**Architecture:** SQLite becomes the source of truth through a focused `MemoryStore`. Retrieval is handled by `MemoryRetriever`, which combines FTS5 BM25 results and vector cosine results with RRF. The Agent graph keeps the same high-level flow but reads/writes through SQLite-backed services and emits optional Langfuse traces.

**Tech Stack:** Python 3.13, FastAPI, LangGraph, Pydantic, SQLite/FTS5, jieba, httpx, numpy, Langfuse, unittest.

---

## File Structure

- Create `backend/app/memory/store.py`: SQLite schema, CRUD for memory items, conversation turns, FTS index, vector rows, rebuild helpers.
- Create `backend/app/memory/tokenizer.py`: `jieba` tokenizer for indexing and query text.
- Create `backend/app/memory/embedding.py`: Alibaba/OpenAI-compatible embedding provider and disabled/failing fallback behavior.
- Create `backend/app/memory/rerank.py`: RRF merge, source weights, final score calculation.
- Create `backend/app/memory/retriever.py`: orchestrates BM25 search, vector search, fallback, RRF, result formatting.
- Create `backend/app/observability/langfuse_client.py`: optional Langfuse wrapper with no-op mode.
- Create `backend/app/evals/runner.py`: local harness runner and optional Langfuse score emission.
- Create `backend/evals/cases/memory_retrieval.jsonl`: starter retrieval cases.
- Modify `backend/app/memory/service.py`: adapt or replace existing JSON logic with SQLite-backed service facade used by the graph.
- Modify `backend/app/agent/graph.py`: use SQLite conversation turns, core context, retrieval debug metadata, and tracing hooks.
- Modify `backend/app/model_provider.py`: strengthen query rewrite instructions for structured memory retrieval.
- Modify `backend/app/main.py`: initialize SQLite memory path and optional observability.
- Modify `backend/requirements.txt`: add `jieba`, `langfuse`, `numpy`.
- Replace/update tests in `backend/tests/`.

## Task 1: SQLite Schema And Store

**Files:**
- Create: `backend/app/memory/store.py`
- Test: `backend/tests/test_memory_store.py`

- [ ] **Step 1: Write failing schema initialization tests**

Test that `MemoryStore(memory_db_path)` creates:

```text
memory_items
conversation_turns
memory_fts
memory_vectors
```

Also test that FTS5 is available by inserting and querying a row.

- [ ] **Step 2: Run the test and verify it fails**

Run:

```powershell
cd backend
$env:PYTHONPATH='.'
python -m unittest tests.test_memory_store -v
```

Expected: fail because `app.memory.store` does not exist.

- [ ] **Step 3: Implement minimal `MemoryStore` schema creation**

Implement:

```python
class MemoryStore:
    def __init__(self, db_path: Path):
        ...

    def initialize(self) -> None:
        ...
```

Use `sqlite3` from the standard library. Fail fast if FTS5 creation fails.

- [ ] **Step 4: Run schema tests**

Expected: pass.

## Task 2: Tokenization

**Files:**
- Create: `backend/app/memory/tokenizer.py`
- Test: `backend/tests/test_memory_tokenizer.py`

- [ ] **Step 1: Write failing tokenizer tests**

Cover:

- Chinese text gets segmented through `jieba`.
- English terms are normalized lowercase.
- Mixed concept text like `React useEffect 依赖数组` keeps useful terms.

- [ ] **Step 2: Run and verify failure**

Expected: import failure.

- [ ] **Step 3: Implement tokenizer**

Expose:

```python
def tokenize_for_search(text: str) -> list[str]: ...
def normalize_search_text(text: str) -> str: ...
```

`normalize_search_text` returns whitespace-joined tokens for FTS5.

- [ ] **Step 4: Run tokenizer tests**

Expected: pass.

## Task 3: Memory Item CRUD And Layering

**Files:**
- Modify: `backend/app/memory/store.py`
- Test: `backend/tests/test_memory_store.py`

- [ ] **Step 1: Write failing upsert tests**

Test:

- `upsert_memory_item(layer="core", kind="preference", ...)` writes one active row.
- Duplicate `dedupe_key` updates existing row and increments score.
- `layer="profile", kind="weakness"` is stored as a structured row.
- `layer="note"` is stored as archival memory.

- [ ] **Step 2: Verify tests fail**

Expected: missing methods.

- [ ] **Step 3: Implement CRUD**

Implement:

```python
upsert_memory_item(...)
get_core_memories(limit: int = 20)
get_memory_item(memory_id: str)
list_active_memory_items(layers: list[str])
archive_low_score_items()
```

- [ ] **Step 4: Run store tests**

Expected: pass.

## Task 4: FTS5 Index Sync And BM25 Search

**Files:**
- Modify: `backend/app/memory/store.py`
- Test: `backend/tests/test_memory_store.py`

- [ ] **Step 1: Write failing FTS tests**

Test:

- Upserted profile/note rows create/update `memory_fts`.
- `search_bm25("React useEffect 依赖数组")` ranks the precise useEffect weakness above a generic React memory.
- `core` rows are excluded from default BM25 search.

- [ ] **Step 2: Verify tests fail**

Expected: missing FTS sync/search.

- [ ] **Step 3: Implement FTS sync**

Build `search_text` from:

```text
layer kind domain topic concept content
```

Normalize through `normalize_search_text`.

- [ ] **Step 4: Implement BM25 search**

Use:

```sql
SELECT memory_id, bm25(memory_fts) AS bm25_rank
FROM memory_fts
WHERE memory_fts MATCH ?
ORDER BY bm25_rank
LIMIT ?
```

Remember SQLite FTS5 BM25 returns lower values as more relevant.

- [ ] **Step 5: Run FTS tests**

Expected: pass.

## Task 5: Conversation Turn Storage And Indexing

**Files:**
- Modify: `backend/app/memory/store.py`
- Test: `backend/tests/test_memory_store.py`

- [ ] **Step 1: Write failing conversation tests**

Test:

- `create_conversation_turn(user_content)` creates pending turn.
- `complete_conversation_turn(turn_id, assistant_content)` updates it.
- Completed turn creates a `memory_items` row with `layer='conversation'`.
- BM25 search can recall the completed turn.

- [ ] **Step 2: Verify failure**

Expected: missing turn methods.

- [ ] **Step 3: Implement turn lifecycle**

Conversation memory content format:

```text
user: ...
assistant: ...
```

- [ ] **Step 4: Run store tests**

Expected: pass.

## Task 6: Embedding Provider

**Files:**
- Create: `backend/app/memory/embedding.py`
- Test: `backend/tests/test_embedding_provider.py`

- [ ] **Step 1: Write failing tests**

Use fake provider tests:

- Missing embedding env disables real provider.
- Fake provider returns deterministic vectors.
- Provider raises clear error on malformed embedding response.

- [ ] **Step 2: Verify failure**

Expected: missing module.

- [ ] **Step 3: Implement provider protocol**

Define:

```python
class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...
```

Implement:

- `FakeEmbeddingProvider`
- `AlibabaCompatibleEmbeddingProvider`
- `get_embedding_provider_from_env()`

Read only:

```text
EMBEDDING_BASE_URL
EMBEDDING_API_KEY
EMBEDDING_MODEL
```

- [ ] **Step 4: Run embedding tests**

Expected: pass.

## Task 7: Vector Storage And Search

**Files:**
- Modify: `backend/app/memory/store.py`
- Test: `backend/tests/test_memory_store.py`

- [ ] **Step 1: Write failing vector tests**

Test:

- `upsert_embedding(memory_id, vector, model, content_hash)` writes vector.
- Same content hash does not require regeneration.
- `search_vectors(query_vector)` returns nearest memory by cosine similarity.

- [ ] **Step 2: Verify failure**

Expected: missing vector methods.

- [ ] **Step 3: Implement vector methods**

Store vector as JSON. Use numpy for cosine similarity.

- [ ] **Step 4: Run store tests**

Expected: pass.

## Task 8: RRF Reranking

**Files:**
- Create: `backend/app/memory/rerank.py`
- Test: `backend/tests/test_rerank.py`

- [ ] **Step 1: Write failing RRF tests**

Test:

- Same `memoryId` from BM25 and vector merges into one result.
- RRF uses ranks, not raw BM25/vector scores.
- Source weights make `profile` rank above equivalent `conversation`.
- Memory score adds small boost.

- [ ] **Step 2: Verify failure**

Expected: missing module.

- [ ] **Step 3: Implement RRF**

Expose:

```python
def rrf_rerank(result_sets: dict[str, list[dict]], top_k: int) -> list[dict]: ...
```

Add retrieval debug metadata.

- [ ] **Step 4: Run rerank tests**

Expected: pass.

## Task 9: Memory Retriever

**Files:**
- Create: `backend/app/memory/retriever.py`
- Test: `backend/tests/test_memory_retriever.py`

- [ ] **Step 1: Write failing retriever tests**

Test:

- Retriever returns BM25 + vector RRF results.
- Embedding failure degrades to BM25-only.
- Returned results include `retrieval` debug metadata.
- `sources` filters layers.

- [ ] **Step 2: Verify failure**

Expected: missing module.

- [ ] **Step 3: Implement `MemoryRetriever`**

Constructor:

```python
MemoryRetriever(store: MemoryStore, embedding_provider: EmbeddingProvider | None)
```

Method:

```python
async def search(query: str, sources: list[str], limit: int = 5) -> list[dict]:
```

- [ ] **Step 4: Run retriever tests**

Expected: pass.

## Task 10: SQLite-Backed Memory Service Facade

**Files:**
- Modify: `backend/app/memory/service.py`
- Test: existing memory service tests updated to SQLite behavior.

- [ ] **Step 1: Rewrite failing service tests**

Replace JSON file assertions with SQLite-backed assertions:

- `upsert_memory(... target_layer="core")`
- `upsert_memory(... target_layer="profile")`
- `search_memory()` delegates to retriever.
- `mark_memory_used()` updates `last_hit_at` and score.
- `clean_memory()` archives low-score rows.

- [ ] **Step 2: Verify failures**

Expected: old implementation incompatible.

- [ ] **Step 3: Adapt `MemoryService` to use `MemoryStore` and `MemoryRetriever`**

Keep public methods stable where possible:

```python
upsert_memory
search_memory
mark_memory_used
clean_memory
append/complete conversation helpers
get_context
```

- [ ] **Step 4: Run memory service tests**

Expected: pass.

## Task 11: Agent Graph Integration

**Files:**
- Modify: `backend/app/agent/graph.py`
- Test: `backend/tests/test_agent_loop.py`, `backend/tests/test_chat_api.py`

- [ ] **Step 1: Write failing graph/API tests**

Test:

- User turn is stored pending then completed.
- Core memories are included in context.
- `searchMemory` returns SQLite retrieval results.
- `usedMemoryIds` validation still rejects hallucinated IDs.
- Memory evaluation writes target layer to SQLite.

- [ ] **Step 2: Verify failures**

Expected: graph still expects JSON-backed behavior.

- [ ] **Step 3: Update graph integration**

Use service methods instead of private JSON reads.

- [ ] **Step 4: Run graph/API tests**

Expected: pass.

## Task 12: Query Rewrite Prompt Updates

**Files:**
- Modify: `backend/app/model_provider.py`
- Test: `backend/tests/test_agent_loop.py` or provider-focused tests.

- [ ] **Step 1: Add tests for fake provider query rewrite**

The fake provider should emit retrieval-oriented queries for weakness lookups.

- [ ] **Step 2: Update real provider prompt**

Require `query` to include:

- user terms
- likely standard concept names
- Chinese/English technical terms
- no unsupported new topics

- [ ] **Step 3: Run provider/agent tests**

Expected: pass.

## Task 13: Optional Langfuse Tracing

**Files:**
- Create: `backend/app/observability/langfuse_client.py`
- Modify: `backend/app/agent/graph.py`
- Test: `backend/tests/test_langfuse_observability.py`

- [ ] **Step 1: Write failing no-op tests**

Test:

- Missing Langfuse env returns no-op tracer.
- No-op tracer does not throw.
- Search metadata can be recorded without credentials.

- [ ] **Step 2: Verify failure**

Expected: missing module.

- [ ] **Step 3: Implement no-op and real wrapper**

Do not log secrets. Do not require keys.

- [ ] **Step 4: Add graph trace calls**

Trace:

- chat request
- plan
- search
- evaluate
- upsert

- [ ] **Step 5: Run observability tests**

Expected: pass.

## Task 14: Evaluation Harness

**Files:**
- Create: `backend/app/evals/runner.py`
- Create: `backend/evals/cases/memory_retrieval.jsonl`
- Test: `backend/tests/test_eval_runner.py`

- [ ] **Step 1: Write failing harness tests**

Test:

- Loads JSONL cases.
- Runs case with fake model and fake embedding.
- Computes Recall@K and MRR.
- Emits local JSON result when Langfuse disabled.

- [ ] **Step 2: Verify failure**

Expected: missing runner.

- [ ] **Step 3: Implement harness runner**

Keep it callable:

```powershell
python -m app.evals.runner --cases backend/evals/cases/memory_retrieval.jsonl
```

- [ ] **Step 4: Run harness tests**

Expected: pass.

## Task 15: Dependency And Verification

**Files:**
- Modify: `backend/requirements.txt`
- Modify: `README.md`

- [ ] **Step 1: Add dependencies**

Add:

```text
jieba
langfuse
numpy
```

- [ ] **Step 2: Update README**

Document:

- SQLite memory DB
- Alibaba embedding env vars
- Langfuse env vars
- no secrets in code
- fallback behavior
- eval harness command

- [ ] **Step 3: Run full backend tests**

Run:

```powershell
cd backend
$env:PYTHONPATH='.'
python -m unittest discover -s tests -v
```

Expected: all tests pass.

- [ ] **Step 4: Run frontend build**

Run:

```powershell
cd frontend
npm run build
```

Expected: build passes.

- [ ] **Step 5: Run harness smoke test**

Run:

```powershell
cd backend
$env:PYTHONPATH='.'
python -m app.evals.runner --cases evals/cases/memory_retrieval.jsonl
```

Expected: prints local JSON metrics.

## Execution Notes

- This project directory is not a Git repository, so commit steps are intentionally omitted.
- Do not migrate legacy `.memory/*.json` data.
- Do not write real API keys into code, tests, docs, or logs.
- If embedding credentials are missing or embedding fails, retrieval must degrade to BM25-only.
- Langfuse must be optional and safe to leave unconfigured.
- Use TDD for every task.
