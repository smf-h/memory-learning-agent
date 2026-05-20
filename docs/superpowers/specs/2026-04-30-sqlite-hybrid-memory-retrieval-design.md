# SQLite Hybrid Memory Retrieval Design

## Goal

Refactor the project from JSON-backed local memory into a production-style SQLite-backed memory system with SQLite FTS5 BM25 search, Alibaba embedding-based vector recall, RRF reranking, Langfuse tracing, and a basic evaluation harness.

## Decisions

- SQLite becomes the source of truth for memory data.
- Existing `.memory/*.json` files are not migrated and are no longer authoritative.
- `core` memory is stored in SQLite but injected into every turn instead of being retrieved by default.
- `profile`, `note`, and `conversation` memory are searchable.
- BM25 uses SQLite FTS5.
- Chinese tokenization uses `jieba` before indexing/searching.
- Vector embeddings use Alibaba DashScope / OpenAI-compatible embedding configuration through environment variables.
- Vector storage uses SQLite tables; Python computes cosine similarity for the current project scale.
- RRF is the first reranking strategy.
- Langfuse is optional and disabled when its environment variables are missing.
- Embedding failures degrade to BM25-only search and emit warnings/traces.
- A basic harness is included to evaluate memory retrieval and agent behavior.

## Environment Variables

Existing chat model variables remain:

```powershell
$env:AI_BASE_URL='...'
$env:AI_API_KEY='...'
$env:AI_MODEL='...'
```

New embedding variables:

```powershell
$env:EMBEDDING_BASE_URL='...'
$env:EMBEDDING_API_KEY='...'
$env:EMBEDDING_MODEL='text-embedding-v4'
```

New Langfuse variables:

```powershell
$env:LANGFUSE_PUBLIC_KEY='...'
$env:LANGFUSE_SECRET_KEY='...'
$env:LANGFUSE_HOST='https://cloud.langfuse.com'
```

Secrets must only be read from environment variables. They must not be committed, logged, or written into docs with real values.

## SQLite Data Model

Database path:

```text
.memory/memory.db
```

### `memory_items`

Primary memory table.

```sql
CREATE TABLE memory_items (
  id TEXT PRIMARY KEY,
  layer TEXT NOT NULL,
  kind TEXT NOT NULL,
  domain TEXT,
  topic TEXT,
  concept TEXT,
  content TEXT NOT NULL,
  dedupe_key TEXT,
  confidence REAL NOT NULL DEFAULT 0.0,
  score REAL NOT NULL DEFAULT 1.0,
  status TEXT NOT NULL DEFAULT 'active',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  last_hit_at TEXT,
  last_decay_at TEXT
);
```

Layers:

- `core`: stable always-injected memory.
- `profile`: structured learning state such as goals, progress, weaknesses.
- `note`: detailed archival memory.
- `conversation`: searchable turn-level conversation memory.
- `summary`: optional future session summaries.
- `archive`: archived memory excluded from default search.

Kinds:

- `preference`
- `goal`
- `progress`
- `weakness`
- `note`
- `conversation`
- `summary`

### `conversation_turns`

Stores raw turn history.

```sql
CREATE TABLE conversation_turns (
  id TEXT PRIMARY KEY,
  user_content TEXT NOT NULL,
  assistant_content TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
```

Each completed user + assistant pair also becomes a `memory_items` row with `layer='conversation'` for retrieval.

### `memory_fts`

SQLite FTS5 index for BM25.

```sql
CREATE VIRTUAL TABLE memory_fts USING fts5(
  memory_id UNINDEXED,
  layer UNINDEXED,
  kind UNINDEXED,
  search_text
);
```

`search_text` is pre-tokenized with `jieba` and includes structured fields:

```text
layer kind domain topic concept content
```

### `memory_vectors`

Stores embeddings for vector recall.

```sql
CREATE TABLE memory_vectors (
  memory_id TEXT PRIMARY KEY,
  embedding_json TEXT NOT NULL,
  embedding_model TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
```

Embeddings are only regenerated when `content_hash` changes.

## Retrieval Flow

`searchMemory(query, sources)` remains the Agent-facing tool.

Internal flow:

1. The model planner rewrites the user question into a retrieval-oriented query.
2. Query is tokenized with `jieba`.
3. SQLite FTS5 returns BM25 top N.
4. Alibaba embedding provider embeds the query.
5. Python cosine similarity returns vector top N from `memory_vectors`.
6. If embedding fails, continue with BM25-only results and record a warning.
7. BM25 and vector results are merged by `memory_id`.
8. RRF computes `rrfScore`.
9. Layer/source weights are applied:
   - `profile`: 1.3
   - `note`: 1.0
   - `conversation`: 0.6
   - `summary`: 0.9
10. Memory lifecycle score is added as a small boost.
11. Top K results are returned to the Agent with debug metadata.

Example result:

```json
{
  "source": "profile",
  "memoryId": "weakness_programming_react_useeffect_dependencies",
  "content": "用户对 useEffect 依赖数组不稳定。",
  "score": 4,
  "retrieval": {
    "bm25Rank": 1,
    "vectorRank": 3,
    "rrfScore": 0.031,
    "sourceWeight": 1.3,
    "normalizedMemoryScore": 0.8,
    "finalScore": 0.0803
  }
}
```

## Agent Flow Changes

The graph remains conceptually the same:

```text
append user turn
build context from core + session summary
plan reply / rewrite query
searchMemory if needed
append assistant turn
evaluate memory
upsert memory
clean memory
```

Changes:

- `build_context` reads `core` memory from SQLite.
- `append_user_message` creates a pending conversation turn.
- `append_assistant_message` completes the turn and indexes it as conversation memory.
- `upsert_memory` writes `core/profile/note` rows into SQLite and updates FTS/vector indexes.
- `usedMemoryIds` must still come from this turn's returned retrieval results.

## Langfuse

Langfuse is optional. If any Langfuse key is missing, tracing is disabled.

When enabled, record:

- trace for `/api/chat`
- span for `build_context`
- generation for model planning
- span for `searchMemory`
- generation for memory evaluation
- span for `upsertMemory`
- span for `cleanMemory`

Search spans should include:

- query
- rewritten query
- sources
- BM25 results
- vector results
- RRF results
- embedding fallback warning
- returned memory IDs
- used memory IDs

## Harness

Add a basic evaluation runner:

```text
backend/app/evals/runner.py
backend/evals/cases/memory_retrieval.jsonl
```

Case shape:

```json
{
  "id": "react_weakness_recall",
  "setupMessages": [
    "我今天学了 React useEffect，但依赖数组还是不清楚。"
  ],
  "query": "我 React 哪里弱？",
  "expectedMemoryIds": [
    "weakness_programming_react_useeffect_dependencies"
  ],
  "expectedLayer": "profile"
}
```

Metrics:

- Recall@K
- MRR
- usedMemoryIds validity
- layer accuracy
- memory pollution

If Langfuse is configured, emit scores to Langfuse. Otherwise print local JSON results.

## Testing Strategy

Use TDD for implementation.

Required test coverage:

- SQLite schema initialization.
- Memory upsert into `core/profile/note`.
- Core context retrieval.
- Conversation turn creation and indexing.
- FTS5 BM25 retrieval prefers more relevant structured memory.
- `jieba` tokenization is applied before FTS insertion/query.
- Vector fallback to BM25 when embedding fails.
- RRF merges BM25/vector results by `memory_id`.
- `usedMemoryIds` validation still rejects non-returned memory IDs.
- Langfuse disabled mode does not require credentials.
- Harness computes Recall@K and MRR.

## Non-Goals

- No migration of existing JSON memory files.
- No external vector database in this phase.
- No model reranker in this phase.
- No knowledge-base retriever in this phase.
- No frontend memory dashboard in this phase.
