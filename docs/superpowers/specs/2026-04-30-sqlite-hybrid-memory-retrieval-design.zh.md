# SQLite 混合记忆检索设计文档

## 目标

将当前项目从 JSON 文件记忆系统重构为生产化的 SQLite 主存储记忆系统，并加入：

- SQLite FTS5 BM25 关键词相关性检索
- 阿里 DashScope / 通义 embedding 向量召回
- RRF 融合重排
- Langfuse 可选链路追踪
- 基础 evaluation harness（评估框架）

## 核心决策

- SQLite 成为记忆数据的唯一主存储。
- 旧的 `.memory/*.json` 文件不迁移，也不再作为权威数据源。
- `core` 记忆存进 SQLite，但默认每轮直接注入 prompt，不走普通检索。
- `profile`、`note`、`conversation` 进入检索系统。
- BM25 使用 SQLite FTS5 实现。
- 中文分词使用 `jieba`。
- 向量 embedding 使用阿里 DashScope / OpenAI-compatible 风格的环境变量配置。
- 向量存在 SQLite 普通表里，当前阶段用 Python 计算 cosine similarity（余弦相似度）。
- 第一版重排使用 RRF。
- Langfuse 没有配置环境变量时自动禁用。
- embedding 失败时降级为 BM25-only 检索，并记录 warning / trace。
- 加一个基础 harness，用来评估召回和 Agent 记忆行为。

## 环境变量

已有聊天模型变量继续保留：

```powershell
$env:AI_BASE_URL='...'
$env:AI_API_KEY='...'
$env:AI_MODEL='...'
```

新增 embedding 变量：

```powershell
$env:EMBEDDING_BASE_URL='...'
$env:EMBEDDING_API_KEY='...'
$env:EMBEDDING_MODEL='text-embedding-v4'
```

新增 Langfuse 变量：

```powershell
$env:LANGFUSE_PUBLIC_KEY='...'
$env:LANGFUSE_SECRET_KEY='...'
$env:LANGFUSE_HOST='https://cloud.langfuse.com'
```

注意：真实 API key 只能从环境变量读取，不能写进代码、测试、README 明文或日志。

## SQLite 数据模型

数据库位置：

```text
.memory/memory.db
```

### `memory_items`

主记忆表。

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

`layer` 分层：

- `core`：长期稳定、每轮都要注入的核心记忆。
- `profile`：学习画像，比如目标、进度、薄弱点。
- `note`：详细主题笔记。
- `conversation`：可检索的一轮对话记忆。
- `summary`：未来可加入的会话总结。
- `archive`：归档记忆，默认不检索。

`kind` 类型：

- `preference`
- `goal`
- `progress`
- `weakness`
- `note`
- `conversation`
- `summary`

### `conversation_turns`

原始对话轮次表。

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

一轮 user + assistant 完成后，也会生成一条 `memory_items(layer='conversation')`，用于检索。

### `memory_fts`

SQLite FTS5 全文检索表，用于 BM25。

```sql
CREATE VIRTUAL TABLE memory_fts USING fts5(
  memory_id UNINDEXED,
  layer UNINDEXED,
  kind UNINDEXED,
  search_text
);
```

`search_text` 使用 `jieba` 分词，并拼入结构化字段：

```text
layer kind domain topic concept content
```

### `memory_vectors`

向量表。

```sql
CREATE TABLE memory_vectors (
  memory_id TEXT PRIMARY KEY,
  embedding_json TEXT NOT NULL,
  embedding_model TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
```

只有内容 hash 变化时，才重新生成 embedding。

## 检索流程

Agent 暴露的工具仍然是：

```text
searchMemory(query, sources)
```

内部流程：

1. 模型 planner 先把用户问题改写成适合检索的 query。
2. query 用 `jieba` 分词。
3. SQLite FTS5 返回 BM25 top N。
4. 阿里 embedding provider 给 query 生成向量。
5. Python 读取 `memory_vectors`，计算 cosine similarity，得到向量 top N。
6. 如果 embedding 失败，降级到 BM25-only，并记录 warning。
7. 按 `memory_id` 合并 BM25 和向量结果。
8. 用 RRF 计算 `rrfScore`。
9. 应用 source/layer 权重：
   - `profile`: 1.3
   - `note`: 1.0
   - `conversation`: 0.6
   - `summary`: 0.9
10. 加入一点 memory lifecycle score 作为加权。
11. 返回 top K 给 Agent。

返回示例：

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

## Agent 流程变化

整体流程仍然是：

```text
记录用户消息
构建 core + summary 上下文
模型规划 / query rewrite
必要时 searchMemory
保存助手回复
评估是否记忆
写入/合并记忆
清理低价值记忆
```

变化点：

- `build_context` 从 SQLite 读取 `core` 记忆。
- `append_user_message` 创建 pending conversation turn。
- `append_assistant_message` 完成 conversation turn，并把整轮对话索引为 `conversation` 记忆。
- `upsert_memory` 将 `core/profile/note` 写入 SQLite，并同步 FTS/vector 索引。
- `usedMemoryIds` 仍然必须来自本轮检索返回结果。

## Langfuse

Langfuse 是可选的。缺少任何 key 时自动禁用。

启用后记录：

- `/api/chat` trace
- `build_context` span
- 模型 planning generation
- `searchMemory` span
- 记忆评估 generation
- `upsertMemory` span
- `cleanMemory` span

`searchMemory` span 记录：

- 原始 query
- 改写 query
- sources
- BM25 结果
- vector 结果
- RRF 结果
- embedding fallback warning
- returned memory IDs
- used memory IDs

## Evaluation Harness

新增：

```text
backend/app/evals/runner.py
backend/evals/cases/memory_retrieval.jsonl
```

case 格式：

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

指标：

- Recall@K
- MRR
- usedMemoryIds validity
- layer accuracy
- memory pollution

如果配置了 Langfuse，就把 score 写到 Langfuse；否则本地打印 JSON 结果。

## 测试策略

使用 TDD。

必须覆盖：

- SQLite schema 初始化。
- `core/profile/note` 写入。
- core context 读取。
- conversation turn 创建和索引。
- FTS5 BM25 能把更相关的结构化记忆排前。
- `jieba` 分词在写入和查询时生效。
- embedding 失败时降级到 BM25。
- RRF 能合并 BM25/vector 结果。
- `usedMemoryIds` 仍拒绝本轮未召回的 ID。
- Langfuse 未配置时不报错。
- harness 能计算 Recall@K 和 MRR。

## 非目标

- 不迁移旧 JSON 记忆文件。
- 这一阶段不接外部向量数据库。
- 这一阶段不接模型 reranker。
- 这一阶段不接知识库 retriever。
- 这一阶段不做前端记忆面板。
