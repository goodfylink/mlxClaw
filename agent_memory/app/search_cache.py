from pathlib import Path
from typing import Any

from agent_memory.app.db import DEFAULT_DB_PATH
from agent_memory.app.memory_store import MemoryStore
from agent_memory.app.models import MemoryCreate, MemoryScope, MemoryType, SearchRequest, SearchResult
from agent_memory.app.retriever import MemoryRetriever
from agent_memory.app.utils import extract_keywords


DEFAULT_MEMORY_FIRST_TYPES = [
    MemoryType.retrieved_knowledge,
    MemoryType.project_state,
    MemoryType.procedural_memory,
    MemoryType.semantic_fact,
]


def memory_types_from_config(values: list[str] | None) -> list[MemoryType]:
    if not values:
        return DEFAULT_MEMORY_FIRST_TYPES
    output = []
    for value in values:
        try:
            output.append(MemoryType(str(value)))
        except ValueError:
            continue
    return output or DEFAULT_MEMORY_FIRST_TYPES


class SearchMemoryCache:
    def __init__(self,db_path: str | Path = DEFAULT_DB_PATH):
        self.store = MemoryStore(db_path)
        self.retriever = MemoryRetriever(db_path)

    def lookup(
            self,
            query: str,
            project_id: str | None = None,
            session_id: str | None = None,
            top_k: int = 5,
            memory_types: list[MemoryType] | None = None,
            min_score: float = 6.0,
            min_confidence: float = 0.6,
            min_keyword_coverage: float = 0.35,
    ) -> tuple[bool,str,list[SearchResult],dict[str,Any]]:
        request = SearchRequest(
            query=query,
            project_id=project_id,
            session_id=session_id,
            memory_types=memory_types or DEFAULT_MEMORY_FIRST_TYPES,
            top_k=top_k,
        )
        response = self.retriever.search(request)
        support = memory_supports_answer(
            query=query,
            results=response.results,
            min_score=min_score,
            min_confidence=min_confidence,
            min_keyword_coverage=min_keyword_coverage,
        )
        context = build_memory_search_context(query,response.results) if support["supported"] else ""
        if support["supported"]:
            self.store.touch_memories(
                [result.memory.id for result in response.results],
                useful=True,
            )
            self.mark_latest_retrieval_used(
                query=query,
                result_ids=[result.memory.id for result in response.results],
            )
        return support["supported"],context,response.results,support

    def mark_latest_retrieval_used(self,query: str,result_ids: list[str]):
        with self.store._connect() as conn:
            row = conn.execute(
                """
                SELECT id FROM memory_retrieval_logs
                WHERE query = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (query,),
            ).fetchone()
            if not row:
                return
            import json

            conn.execute(
                """
                UPDATE memory_retrieval_logs
                SET used_for_context = 1,
                    result_ids_json = ?
                WHERE id = ?
                """,
                (json.dumps(result_ids,ensure_ascii=False),row["id"]),
            )
            conn.commit()

    def save_search_results(
            self,
            query: str,
            results: list[dict] | list[Any],
            project_id: str | None = None,
            session_id: str | None = None,
            ttl_days: int | None = 30,
            confidence: float = 0.72,
            importance: float = 0.55,
            max_results: int = 5,
    ):
        content = build_retrieved_knowledge_content(query,results,max_results=max_results)
        if not content:
            return None
        first_source = first_result_url(results)
        return self.store.create(MemoryCreate(
            type=MemoryType.retrieved_knowledge,
            scope=MemoryScope.project if project_id else MemoryScope.global_,
            project_id=project_id,
            session_id=session_id,
            content=content,
            keywords=extract_keywords(query + "\n" + content),
            tags=["retrieved","search-cache"],
            source=first_source,
            confidence=confidence,
            importance=importance,
            ttl_days=ttl_days,
        ))


def memory_supports_answer(
        query: str,
        results: list[SearchResult],
        min_score: float,
        min_confidence: float,
        min_keyword_coverage: float,
) -> dict[str,Any]:
    if not results:
        return {"supported": False, "reason": "no_memory_results"}

    best = results[0]
    if best.score < min_score:
        return {
            "supported": False,
            "reason": "score_below_threshold",
            "best_score": best.score,
        }
    if best.memory.confidence < min_confidence:
        return {
            "supported": False,
            "reason": "confidence_below_threshold",
            "best_confidence": best.memory.confidence,
        }

    coverage = keyword_coverage(query,[item.memory for item in results])
    if coverage < min_keyword_coverage:
        return {
            "supported": False,
            "reason": "keyword_coverage_below_threshold",
            "keyword_coverage": coverage,
        }

    return {
        "supported": True,
        "reason": "memory_supported",
        "best_score": best.score,
        "best_confidence": best.memory.confidence,
        "keyword_coverage": coverage,
    }


def keyword_coverage(query: str,memories) -> float:
    query_keywords = extract_keywords(query)
    if not query_keywords:
        return 1.0
    haystack = "\n".join(
        [
            memory.content + "\n" + " ".join(memory.keywords) + "\n" + " ".join(memory.tags)
            for memory in memories
        ]
    ).lower()
    matched = sum(1 for keyword in query_keywords if keyword.lower() in haystack)
    return matched / max(len(query_keywords),1)


def build_memory_search_context(query: str,results: list[SearchResult]) -> str:
    if not results:
        return ""
    lines = [
        "以下是本地记忆检索结果，优先作为回答依据。",
        "如果记忆不足以回答，请明确说明不确定。",
        f"记忆查询：{query}",
        "",
    ]
    for index,result in enumerate(results,1):
        memory = result.memory
        lines.extend([
            f"[memory {index}]",
            f"type: {memory.type.value}",
            f"confidence: {memory.confidence:.2f}",
            f"score: {result.score:.2f}",
            f"content: {memory.content}",
            "",
        ])
    return "\n".join(lines).strip()


def build_retrieved_knowledge_content(
        query: str,
        results: list[dict] | list[Any],
        max_results: int = 5,
) -> str:
    normalized = normalize_search_results(results)[:max_results]
    if not normalized:
        return ""
    lines = [f"Retrieved knowledge for query: {query}", ""]
    for index,result in enumerate(normalized,1):
        title = result.get("title","").strip()
        url = result.get("url","").strip()
        snippet = result.get("snippet","").strip()
        if not (title or snippet):
            continue
        lines.extend([
            f"Source {index}: {title}",
            f"URL: {url}",
            f"Summary: {snippet}",
            "",
        ])
    return "\n".join(lines).strip()


def normalize_search_results(results: list[dict] | list[Any]) -> list[dict]:
    output = []
    for result in results or []:
        if isinstance(result,dict):
            output.append({
                "title": str(result.get("title","")),
                "url": str(result.get("url","")),
                "snippet": str(result.get("snippet","")),
            })
            continue
        if hasattr(result,"to_dict"):
            output.append(result.to_dict())
            continue
        output.append({
            "title": str(getattr(result,"title","")),
            "url": str(getattr(result,"url","")),
            "snippet": str(getattr(result,"snippet","")),
        })
    return output


def first_result_url(results: list[dict] | list[Any]) -> str | None:
    for result in normalize_search_results(results):
        url = result.get("url")
        if url:
            return url
    return None
