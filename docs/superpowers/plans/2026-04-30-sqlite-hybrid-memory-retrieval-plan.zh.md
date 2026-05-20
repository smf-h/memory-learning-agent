# SQLite 混合记忆检索实现计划

> **给 AI 编程 Agent 的要求：** 实现本计划时必须使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans`。每个步骤使用 checkbox（`- [ ]`）追踪。

**目标：** 将项目从 JSON 文件记忆系统重构成 SQLite 主存储，并加入 SQLite FTS5 BM25、阿里 embedding 向量召回、RRF 重排、可选 Langfuse 追踪和基础 harness。

**架构：** SQLite 通过 `MemoryStore` 成为唯一主存储。`MemoryRetriever` 负责组合 FTS5 BM25 和向量 cosine 检索，并用 RRF 重排。Agent graph 保留原本高层流程，但所有记忆读写都改为 SQLite 服务，并在关键节点记录可选 Langfuse trace。

**技术栈：** Python 3.13、FastAPI、LangGraph、Pydantic、SQLite/FTS5、jieba、httpx、numpy、Langfuse、unittest。

---

## 文件结构

- 新建 `backend/app/memory/store.py`：SQLite schema、memory CRUD、conversation turn、FTS 索引、向量表、rebuild helper。
- 新建 `backend/app/memory/tokenizer.py`：`jieba` 分词，用于写入索引和查询。
- 新建 `backend/app/memory/embedding.py`：阿里/OpenAI-compatible embedding provider、fake provider、失败降级接口。
- 新建 `backend/app/memory/rerank.py`：RRF 合并、source 权重、final score。
- 新建 `backend/app/memory/retriever.py`：编排 BM25、vector、fallback、RRF、返回结果格式。
- 新建 `backend/app/observability/langfuse_client.py`：Langfuse 可选包装器和 no-op 模式。
- 新建 `backend/app/evals/runner.py`：本地 harness runner，可选写入 Langfuse score。
- 新建 `backend/evals/cases/memory_retrieval.jsonl`：初始评估 case。
- 修改 `backend/app/memory/service.py`：用 SQLite-backed facade 替代 JSON 逻辑。
- 修改 `backend/app/agent/graph.py`：使用 SQLite conversation turn、core context、retrieval debug metadata、tracing hook。
- 修改 `backend/app/model_provider.py`：增强 query rewrite 提示词。
- 修改 `backend/app/main.py`：初始化 SQLite memory path 和可选 observability。
- 修改 `backend/requirements.txt`：加入 `jieba`、`langfuse`、`numpy`。
- 更新或重写 `backend/tests/` 里的相关测试。

## 任务 1：SQLite Schema 和 Store

**文件：**
- 新建：`backend/app/memory/store.py`
- 测试：`backend/tests/test_memory_store.py`

- [ ] **步骤 1：写失败测试**

测试 `MemoryStore(memory_db_path)` 会创建：

```text
memory_items
conversation_turns
memory_fts
memory_vectors
```

同时测试 FTS5 可用：插入一条数据后能查询。

- [ ] **步骤 2：运行测试，确认失败**

```powershell
cd backend
$env:PYTHONPATH='.'
python -m unittest tests.test_memory_store -v
```

预期：失败，因为 `app.memory.store` 还不存在。

- [ ] **步骤 3：实现最小 `MemoryStore` schema 初始化**

实现：

```python
class MemoryStore:
    def __init__(self, db_path: Path):
        ...

    def initialize(self) -> None:
        ...
```

使用标准库 `sqlite3`。如果 FTS5 创建失败，直接 fail-fast 抛错。

- [ ] **步骤 4：运行 schema 测试**

预期：通过。

## 任务 2：分词器

**文件：**
- 新建：`backend/app/memory/tokenizer.py`
- 测试：`backend/tests/test_memory_tokenizer.py`

- [ ] **步骤 1：写失败测试**

覆盖：

- 中文文本通过 `jieba` 分词。
- 英文术语转小写。
- `React useEffect 依赖数组` 这种混合文本保留有用 token。

- [ ] **步骤 2：运行测试，确认失败**

预期：模块不存在。

- [ ] **步骤 3：实现 tokenizer**

暴露：

```python
def tokenize_for_search(text: str) -> list[str]: ...
def normalize_search_text(text: str) -> str: ...
```

`normalize_search_text` 返回空格连接的 tokens，供 FTS5 使用。

- [ ] **步骤 4：运行 tokenizer 测试**

预期：通过。

## 任务 3：Memory Item CRUD 和分层写入

**文件：**
- 修改：`backend/app/memory/store.py`
- 测试：`backend/tests/test_memory_store.py`

- [ ] **步骤 1：写失败 upsert 测试**

测试：

- `upsert_memory_item(layer="core", kind="preference", ...)` 写入一条 active row。
- 相同 `dedupe_key` 更新已有 row 并增加 score。
- `layer="profile", kind="weakness"` 写成结构化 row。
- `layer="note"` 写成 archival memory。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少方法。

- [ ] **步骤 3：实现 CRUD**

实现：

```python
upsert_memory_item(...)
get_core_memories(limit: int = 20)
get_memory_item(memory_id: str)
list_active_memory_items(layers: list[str])
archive_low_score_items()
```

- [ ] **步骤 4：运行 store 测试**

预期：通过。

## 任务 4：FTS5 索引同步和 BM25 检索

**文件：**
- 修改：`backend/app/memory/store.py`
- 测试：`backend/tests/test_memory_store.py`

- [ ] **步骤 1：写失败 FTS 测试**

测试：

- upsert 的 profile/note row 会同步写入 `memory_fts`。
- `search_bm25("React useEffect 依赖数组")` 将具体 useEffect 薄弱点排在泛泛 React 记忆前。
- `core` 默认排除出 BM25 检索。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少 FTS sync/search。

- [ ] **步骤 3：实现 FTS 同步**

`search_text` 拼接：

```text
layer kind domain topic concept content
```

再通过 `normalize_search_text` 分词归一化。

- [ ] **步骤 4：实现 BM25 检索**

使用：

```sql
SELECT memory_id, bm25(memory_fts) AS bm25_rank
FROM memory_fts
WHERE memory_fts MATCH ?
ORDER BY bm25_rank
LIMIT ?
```

注意：SQLite FTS5 的 BM25 分数是越小越相关。

- [ ] **步骤 5：运行 FTS 测试**

预期：通过。

## 任务 5：Conversation Turn 存储和索引

**文件：**
- 修改：`backend/app/memory/store.py`
- 测试：`backend/tests/test_memory_store.py`

- [ ] **步骤 1：写失败 conversation 测试**

测试：

- `create_conversation_turn(user_content)` 创建 pending turn。
- `complete_conversation_turn(turn_id, assistant_content)` 更新 turn。
- 完成后的 turn 生成一条 `memory_items(layer='conversation')`。
- BM25 可以召回该轮对话。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少 turn 方法。

- [ ] **步骤 3：实现 turn lifecycle**

conversation memory 内容格式：

```text
user: ...
assistant: ...
```

- [ ] **步骤 4：运行 store 测试**

预期：通过。

## 任务 6：Embedding Provider

**文件：**
- 新建：`backend/app/memory/embedding.py`
- 测试：`backend/tests/test_embedding_provider.py`

- [ ] **步骤 1：写失败测试**

使用 fake provider 测试：

- 缺少 embedding 环境变量时不启用真实 provider。
- fake provider 返回确定性向量。
- embedding 响应格式错误时抛清晰错误。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少模块。

- [ ] **步骤 3：实现 provider 协议**

定义：

```python
class EmbeddingProvider(Protocol):
    async def embed(self, text: str) -> list[float]: ...
```

实现：

- `FakeEmbeddingProvider`
- `AlibabaCompatibleEmbeddingProvider`
- `get_embedding_provider_from_env()`

只读取：

```text
EMBEDDING_BASE_URL
EMBEDDING_API_KEY
EMBEDDING_MODEL
```

- [ ] **步骤 4：运行 embedding 测试**

预期：通过。

## 任务 7：向量存储和搜索

**文件：**
- 修改：`backend/app/memory/store.py`
- 测试：`backend/tests/test_memory_store.py`

- [ ] **步骤 1：写失败 vector 测试**

测试：

- `upsert_embedding(memory_id, vector, model, content_hash)` 写入向量。
- 内容 hash 相同则不需要重新生成。
- `search_vectors(query_vector)` 用 cosine similarity 返回最近记忆。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少 vector 方法。

- [ ] **步骤 3：实现 vector 方法**

向量以 JSON 保存。使用 numpy 计算 cosine similarity。

- [ ] **步骤 4：运行 store 测试**

预期：通过。

## 任务 8：RRF 重排

**文件：**
- 新建：`backend/app/memory/rerank.py`
- 测试：`backend/tests/test_rerank.py`

- [ ] **步骤 1：写失败 RRF 测试**

测试：

- BM25 和 vector 里的同一 `memoryId` 合并成一个结果。
- RRF 使用 rank，不直接使用 BM25/vector 原始分数。
- source weight 让 `profile` 优先于等价 `conversation`。
- memory score 只提供小幅加成。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少模块。

- [ ] **步骤 3：实现 RRF**

暴露：

```python
def rrf_rerank(result_sets: dict[str, list[dict]], top_k: int) -> list[dict]: ...
```

附带 retrieval debug metadata。

- [ ] **步骤 4：运行 rerank 测试**

预期：通过。

## 任务 9：Memory Retriever

**文件：**
- 新建：`backend/app/memory/retriever.py`
- 测试：`backend/tests/test_memory_retriever.py`

- [ ] **步骤 1：写失败 retriever 测试**

测试：

- Retriever 返回 BM25 + vector + RRF 结果。
- embedding 失败时降级 BM25-only。
- 返回结果包含 `retrieval` debug metadata。
- `sources` 可以过滤 layer。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少模块。

- [ ] **步骤 3：实现 `MemoryRetriever`**

构造函数：

```python
MemoryRetriever(store: MemoryStore, embedding_provider: EmbeddingProvider | None)
```

方法：

```python
async def search(query: str, sources: list[str], limit: int = 5) -> list[dict]:
```

- [ ] **步骤 4：运行 retriever 测试**

预期：通过。

## 任务 10：SQLite-backed MemoryService Facade

**文件：**
- 修改：`backend/app/memory/service.py`
- 测试：更新现有 memory service 测试为 SQLite 行为。

- [ ] **步骤 1：重写失败 service 测试**

用 SQLite 断言替代 JSON 文件断言：

- `upsert_memory(... target_layer="core")`
- `upsert_memory(... target_layer="profile")`
- `search_memory()` 委托 retriever。
- `mark_memory_used()` 更新 `last_hit_at` 和 score。
- `clean_memory()` 归档低分 row。

- [ ] **步骤 2：运行测试，确认失败**

预期：旧实现不兼容。

- [ ] **步骤 3：改造 `MemoryService` 使用 `MemoryStore` 和 `MemoryRetriever`**

尽量保持公开方法稳定：

```python
upsert_memory
search_memory
mark_memory_used
clean_memory
append/complete conversation helpers
get_context
```

- [ ] **步骤 4：运行 memory service 测试**

预期：通过。

## 任务 11：Agent Graph 集成

**文件：**
- 修改：`backend/app/agent/graph.py`
- 测试：`backend/tests/test_agent_loop.py`、`backend/tests/test_chat_api.py`

- [ ] **步骤 1：写失败 graph/API 测试**

测试：

- user turn 先 pending，再 completed。
- core memories 被注入 context。
- `searchMemory` 返回 SQLite 检索结果。
- `usedMemoryIds` 仍拒绝本轮未召回 ID。
- memory evaluation 写入 SQLite 对应 layer。

- [ ] **步骤 2：运行测试，确认失败**

预期：graph 仍依赖 JSON 旧行为。

- [ ] **步骤 3：更新 graph 集成**

使用 service 方法，不再直接读 JSON 私有方法。

- [ ] **步骤 4：运行 graph/API 测试**

预期：通过。

## 任务 12：Query Rewrite Prompt 更新

**文件：**
- 修改：`backend/app/model_provider.py`
- 测试：`backend/tests/test_agent_loop.py` 或 provider 相关测试。

- [ ] **步骤 1：为 fake provider 写 query rewrite 测试**

fake provider 对薄弱点查询应输出更适合检索的 query。

- [ ] **步骤 2：更新真实 provider prompt**

要求 `query` 包含：

- 用户原始关键词
- 可能的标准概念名
- 中英文技术术语
- 不加入无根据的新主题

- [ ] **步骤 3：运行 provider/agent 测试**

预期：通过。

## 任务 13：可选 Langfuse Tracing

**文件：**
- 新建：`backend/app/observability/langfuse_client.py`
- 修改：`backend/app/agent/graph.py`
- 测试：`backend/tests/test_langfuse_observability.py`

- [ ] **步骤 1：写失败 no-op 测试**

测试：

- 缺少 Langfuse 环境变量时返回 no-op tracer。
- no-op tracer 不抛错。
- 没有凭证时也能记录 search metadata 调用。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少模块。

- [ ] **步骤 3：实现 no-op 和真实 wrapper**

不要记录 secrets。不要强制要求 key 存在。

- [ ] **步骤 4：给 graph 加 trace 调用**

记录：

- chat request
- plan
- search
- evaluate
- upsert

- [ ] **步骤 5：运行 observability 测试**

预期：通过。

## 任务 14：Evaluation Harness

**文件：**
- 新建：`backend/app/evals/runner.py`
- 新建：`backend/evals/cases/memory_retrieval.jsonl`
- 测试：`backend/tests/test_eval_runner.py`

- [ ] **步骤 1：写失败 harness 测试**

测试：

- 读取 JSONL cases。
- 使用 fake model 和 fake embedding 跑 case。
- 计算 Recall@K 和 MRR。
- Langfuse 未配置时输出本地 JSON 结果。

- [ ] **步骤 2：运行测试，确认失败**

预期：缺少 runner。

- [ ] **步骤 3：实现 harness runner**

命令：

```powershell
python -m app.evals.runner --cases backend/evals/cases/memory_retrieval.jsonl
```

- [ ] **步骤 4：运行 harness 测试**

预期：通过。

## 任务 15：依赖和最终验证

**文件：**
- 修改：`backend/requirements.txt`
- 修改：`README.md`

- [ ] **步骤 1：添加依赖**

加入：

```text
jieba
langfuse
numpy
```

- [ ] **步骤 2：更新 README**

说明：

- SQLite memory DB
- 阿里 embedding 环境变量
- Langfuse 环境变量
- 不要把 secrets 写进代码
- embedding 失败降级行为
- eval harness 命令

- [ ] **步骤 3：运行后端全量测试**

```powershell
cd backend
$env:PYTHONPATH='.'
python -m unittest discover -s tests -v
```

预期：全部通过。

- [ ] **步骤 4：运行前端构建**

```powershell
cd frontend
npm run build
```

预期：构建通过。

- [ ] **步骤 5：运行 harness smoke test**

```powershell
cd backend
$env:PYTHONPATH='.'
python -m app.evals.runner --cases evals/cases/memory_retrieval.jsonl
```

预期：打印本地 JSON metrics。

## 执行注意事项

- 当前项目目录不是 Git 仓库，所以计划里不写 commit 步骤。
- 不迁移旧 `.memory/*.json` 数据。
- 不要把真实 API key 写入代码、测试、文档或日志。
- embedding credentials 缺失或 embedding 失败时，检索必须降级为 BM25-only。
- Langfuse 必须是可选的，未配置时项目仍能正常运行。
- 每个任务都按 TDD 执行：先写失败测试，再实现。
