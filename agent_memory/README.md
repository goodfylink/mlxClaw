# Agent Memory

Local Agent Memory is a small memory service for Agent, chatbot, and AI IDE workflows.
It uses SQLite plus FTS5 and keyword/tag scoring. It does not use embeddings or a vector database.

## Install

```bash
cd agent_memory
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Initialize Database

```bash
python scripts/init_db.py
```

The default database path is:

```text
agent_memory/data/memory.db
```

## Start FastAPI

From the repository root:

```bash
uvicorn agent_memory.app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

## Create Memory

```bash
curl -X POST http://127.0.0.1:8000/memories \
  -H 'Content-Type: application/json' \
  -d '{
    "type": "procedural_memory",
    "scope": "project",
    "project_id": "mlx-lora",
    "content": "小数据集 LoRA 微调时，iters 不宜太大，可以先用 100 到 150 步。",
    "keywords": ["LoRA", "iters", "过拟合"],
    "tags": ["training", "workflow"],
    "confidence": 0.95,
    "importance": 0.9
  }'
```

## Search Memory

```bash
curl -X POST http://127.0.0.1:8000/memories/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "LoRA iters 太大为什么会过拟合，应该怎么做",
    "project_id": "mlx-lora",
    "top_k": 5
  }'
```

## Inject Context

```bash
curl -X POST http://127.0.0.1:8000/context/inject \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "LoRA iters 太大为什么会过拟合，应该怎么做",
    "project_id": "mlx-lora",
    "session_id": "local-session",
    "top_k": 5
  }'
```

Response format:

```text
[Relevant Memories]
1. type=procedural_memory, confidence=0.95
   小数据集 LoRA 微调时，iters 不宜太大，可以先用 100 到 150 步。
```

## Memory-First Search Cache

The repository chat flow can use memory before web search:

```text
user query
  -> retrieval decision says search is needed
  -> lookup retrieved_knowledge/project_state/procedural_memory in Agent Memory
  -> if memory score/confidence/keyword coverage is high enough, inject memory context
  -> otherwise run web search
  -> cache search snippets as retrieved_knowledge with TTL
```

The integration is configured in `openclaw_config.json`:

```json
{
  "memory": {
    "enabled": true,
    "memory_first_enabled": true,
    "memory_min_score": 6.0,
    "memory_min_confidence": 0.6,
    "memory_min_keyword_coverage": 0.35,
    "cache_search_results": true,
    "search_cache_ttl_days": 30
  }
}
```

If memory is insufficient, the chat handler falls back to web search and writes the search result summary back as `retrieved_knowledge`.

## Extract Candidate Memories

The extractor is rule based and does not call an LLM.

```bash
curl -X POST http://127.0.0.1:8000/memories/extract \
  -H 'Content-Type: application/json' \
  -d '{
    "text": "以后回答都用中文简洁解释。这个项目使用 FastAPI 和 SQLite。",
    "project_id": "agent-memory",
    "session_id": "s1"
  }'
```

The endpoint returns candidates only. Review them and save selected candidates with `POST /memories`.

## JSONL Import/Export

Import:

```bash
python scripts/import_jsonl.py memories.jsonl --upsert
```

Export non-expired memories:

```bash
python scripts/export_jsonl.py memories.export.jsonl
```

## Why No Vector Database

This module is designed for local, inspectable, low-dependency memory. SQLite is easy to embed, back up, test, and ship with an Agent process. FTS5 provides fast lexical search over content, keywords, and tags without running an embedding model.

## Keyword Search Tradeoffs

Advantages:

- Deterministic and easy to debug.
- Works offline.
- Cheap and fast for small to medium local memory stores.
- Supports exact technical terms such as `LoRA`, `GRPO`, `SQLite`, `FTS5`, and project tags.

Limitations:

- It does not understand semantic similarity as well as embeddings.
- Recall depends on good keywords, tags, and clear memory content.
- Chinese tokenization is simple, so important Chinese terms should be saved as keywords.
- Synonyms need explicit wording, tags, or procedural extraction rules.

## Memory Evolution

Memory evolution is content-level and strategy-level maintenance. It does not train the model.

Content evolution:

```text
conversation/search usage
  -> new memories
  -> duplicate merge
  -> stale memory decay
  -> useful memory strengthening
  -> expired/low-value memory archive
```

Strategy evolution:

```text
retrieval logs
  -> candidate scoring policy
  -> replay evaluation
  -> promotion if better
  -> future retrieval uses promoted weights
```

Run it offline:

```bash
python scripts/evolve_memory.py
```

Dry run:

```bash
python scripts/evolve_memory.py --dry-run
```

Evaluate and promote a candidate retrieval policy:

```bash
python scripts/evolve_memory.py \
  --policy-name keyword-heavy \
  --policy-json '{"keyword_weight": 3.0, "tag_weight": 2.5}' \
  --promote-if-better
```

API endpoints:

```text
POST /memories/evolve
POST /memory-policies/evaluate
```

Promoted policy parameters are stored in SQLite and read by the retriever on subsequent searches.
