import math
import sqlite3
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from agent_memory.app.db import DEFAULT_DB_PATH
from agent_memory.app.memory_store import MemoryStore, row_to_memory
from agent_memory.app.models import Memory, MemoryType, SearchRequest, SearchResponse, SearchResult
from agent_memory.app.utils import extract_keywords, new_id, parse_datetime, to_iso, utc_now


DEFAULT_SCORING_POLICY = {
    "keyword_weight": 2.0,
    "tag_weight": 3.0,
    "project_boost": 2.0,
    "importance_weight": 2.0,
    "confidence_weight": 1.0,
    "recency_weight": 1.0,
    "type_boost_weight": 1.0,
}


class MemoryRetriever:
    def __init__(self,db_path: str | Path = DEFAULT_DB_PATH):
        self.store = MemoryStore(db_path)

    def search(self,request: SearchRequest) -> SearchResponse:
        return self.search_with_policy(
            request,
            policy=self.current_policy_params(),
            log=True,
            touch=True,
        )

    def search_with_policy(
            self,
            request: SearchRequest,
            policy: dict[str,float] | None = None,
            log: bool = False,
            touch: bool = False,
    ) -> SearchResponse:
        query_keywords = extract_keywords(request.query,request.keywords)
        policy = policy or self.current_policy_params()
        rows = self._fts_search(request,query_keywords)
        if not rows:
            rows = self._like_search(request,query_keywords)

        seen = set()
        results: list[SearchResult] = []
        for row in rows:
            memory = row_to_memory(row)
            if memory.id in seen:
                continue
            seen.add(memory.id)
            score,reasons = score_memory(
                memory=memory,
                query=request.query,
                query_keywords=query_keywords,
                project_id=request.project_id,
                session_id=request.session_id,
                fts_score=float(row["fts_score"] or 0.0) if "fts_score" in row.keys() else 0.0,
                policy=policy,
            )
            results.append(SearchResult(memory=memory,score=round(score,4),reasons=reasons))

        results.sort(key=lambda item: item.score,reverse=True)
        results = results[:request.top_k]
        if touch:
            self.store.touch_memories([result.memory.id for result in results])
        if log:
            self.record_retrieval(request,results)
        return SearchResponse(
            query=request.query,
            keywords=query_keywords,
            results=results,
        )

    def current_policy_params(self) -> dict[str,float]:
        with self.store._connect() as conn:
            row = conn.execute(
                """
                SELECT params_json FROM memory_policies
                WHERE status = 'active'
                ORDER BY promoted_at DESC, created_at DESC
                LIMIT 1
                """
            ).fetchone()
        params = dict(DEFAULT_SCORING_POLICY)
        if row:
            try:
                loaded = json.loads(row["params_json"])
                if isinstance(loaded,dict):
                    params.update({
                        key: float(value)
                        for key,value in loaded.items()
                        if key in params
                    })
            except (TypeError,ValueError,json.JSONDecodeError):
                pass
        return params

    def record_retrieval(self,request: SearchRequest,results: list[SearchResult],used_for_context: bool = False):
        with self.store._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_retrieval_logs (
                    id,query,project_id,session_id,memory_types_json,result_ids_json,
                    top_score,used_for_context,created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    new_id(),
                    request.query,
                    request.project_id,
                    request.session_id,
                    json.dumps(
                        [item.value for item in request.memory_types or []],
                        ensure_ascii=False,
                    ),
                    json.dumps([result.memory.id for result in results],ensure_ascii=False),
                    results[0].score if results else 0.0,
                    1 if used_for_context else 0,
                    to_iso(utc_now()),
                ),
            )
            conn.commit()

    def _fts_search(self,request: SearchRequest,keywords: list[str]):
        if not keywords and not request.query.strip():
            return []
        match_expr = build_fts_query(keywords or [request.query])
        if not match_expr:
            return []

        where,params = self._filters(request)
        sql = (
            "SELECT m.*, -bm25(memory_fts) AS fts_score "
            "FROM memory_fts JOIN memories m ON m.id = memory_fts.id "
            "WHERE memory_fts MATCH ? "
        )
        params = [match_expr,*params]
        if where:
            sql += " AND " + where
        sql += " ORDER BY fts_score DESC LIMIT ?"
        params.append(max(request.top_k * 8,20))

        try:
            with self.store._connect() as conn:
                return conn.execute(sql,params).fetchall()
        except sqlite3.OperationalError:
            return []

    def _like_search(self,request: SearchRequest,keywords: list[str]):
        terms = keywords or extract_keywords(request.query) or [request.query]
        terms = [term for term in terms if str(term).strip()]
        if not terms:
            return []

        where,params = self._filters(request)
        like_parts = []
        like_params: list[Any] = []
        for term in terms:
            pattern = f"%{term}%"
            like_parts.append(
                "(content LIKE ? OR keywords_json LIKE ? OR tags_json LIKE ?)"
            )
            like_params.extend([pattern,pattern,pattern])

        sql = "SELECT *, 0.0 AS fts_score FROM memories WHERE "
        clauses = []
        if where:
            clauses.append(where)
        clauses.append("(" + " OR ".join(like_parts) + ")")
        sql += " AND ".join(clauses)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params = [*params,*like_params,max(request.top_k * 8,20)]

        with self.store._connect() as conn:
            return conn.execute(sql,params).fetchall()

    def _filters(self,request: SearchRequest) -> tuple[str,list[Any]]:
        clauses = ["COALESCE(status,'active') = 'active'","(expires_at IS NULL OR expires_at > ?)"]
        params: list[Any] = [to_iso(utc_now())]

        visibility,visibility_params = visibility_filter(
            project_id=request.project_id,
            session_id=request.session_id,
        )
        if visibility:
            clauses.append(visibility)
            params.extend(visibility_params)

        if request.memory_types:
            placeholders = ",".join("?" for _ in request.memory_types)
            clauses.append(f"type IN ({placeholders})")
            params.extend([item.value for item in request.memory_types])

        return " AND ".join(clauses),params


def visibility_filter(project_id: str | None,session_id: str | None) -> tuple[str,list[Any]]:
    clauses = ["scope = 'global'"]
    params: list[Any] = []
    if project_id:
        clauses.append("(scope = 'project' AND project_id = ?)")
        params.append(project_id)
    else:
        clauses.append("(scope = 'project' AND project_id IS NULL)")
    if session_id:
        clauses.append("(scope = 'session' AND session_id = ?)")
        params.append(session_id)
    else:
        clauses.append("(scope = 'session' AND session_id IS NULL)")
    return "(" + " OR ".join(clauses) + ")",params


def build_fts_query(terms: list[str]) -> str:
    safe_terms = []
    for term in terms:
        cleaned = str(term).strip().replace('"',' ')
        if not cleaned:
            continue
        safe_terms.append(f'"{cleaned}"')
    return " OR ".join(safe_terms)


def score_memory(
        memory: Memory,
        query: str,
        query_keywords: list[str],
        project_id: str | None,
        session_id: str | None,
        fts_score: float = 0.0,
        policy: dict[str,float] | None = None,
) -> tuple[float,list[str]]:
    policy = policy or DEFAULT_SCORING_POLICY
    reasons = []
    content_lower = memory.content.lower()
    memory_keywords = {item.lower() for item in memory.keywords}
    memory_tags = {item.lower() for item in memory.tags}
    query_terms = {item.lower() for item in query_keywords}

    keyword_match_count = sum(
        1 for term in query_terms
        if term in memory_keywords or term in content_lower
    )
    tag_match_count = sum(1 for term in query_terms if term in memory_tags)

    score = float(fts_score)
    if fts_score:
        reasons.append(f"fts={fts_score:.3f}")
    if keyword_match_count:
        score += keyword_match_count * policy["keyword_weight"]
        reasons.append(f"keyword_match={keyword_match_count}")
    if tag_match_count:
        score += tag_match_count * policy["tag_weight"]
        reasons.append(f"tag_match={tag_match_count}")

    if project_id and memory.project_id == project_id:
        score += policy["project_boost"]
        reasons.append("project_match")

    boost = type_boost(memory.type,query,session_id,memory.session_id)
    if boost:
        score += boost * policy["type_boost_weight"]
        reasons.append(f"type_boost={boost}")

    score += memory.importance * policy["importance_weight"]
    score += memory.confidence * policy["confidence_weight"]
    reasons.append(f"importance={memory.importance:.2f}")
    reasons.append(f"confidence={memory.confidence:.2f}")

    recency = recency_boost(memory.updated_at)
    if recency:
        score += recency * policy["recency_weight"]
        reasons.append(f"recency={recency:.2f}")

    return score,reasons


def type_boost(
        memory_type: MemoryType,
        query: str,
        session_id: str | None,
        memory_session_id: str | None,
) -> float:
    text = query.lower()
    if memory_type == MemoryType.preference and any(
        term in text for term in ["以后","偏好","风格","回答方式","preference","style"]
    ):
        return 2.0
    if memory_type == MemoryType.project_state and any(
        term in text for term in ["项目","仓库","配置","模型","adapter","技术栈","repo","project"]
    ):
        return 2.0
    if memory_type == MemoryType.procedural_memory and any(
        term in text for term in ["怎么做","流程","步骤","避免","应该","workflow","step"]
    ):
        return 2.0
    if memory_type == MemoryType.retrieved_knowledge and any(
        term in text for term in ["是什么","原理","概念","文档","知识点","docs","concept"]
    ):
        return 1.5
    if memory_type == MemoryType.working_memory and session_id and memory_session_id == session_id:
        return 1.0
    return 0.0


def recency_boost(updated_at) -> float:
    updated = parse_datetime(updated_at)
    if updated is None:
        return 0.0
    age = utc_now() - updated
    if age < timedelta(seconds=0):
        return 1.0
    days = max(0.0,age.total_seconds() / 86400)
    return max(0.0,min(1.0,1.0 - math.log1p(days) / math.log1p(30)))
