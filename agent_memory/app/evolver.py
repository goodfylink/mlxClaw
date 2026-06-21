import json
import re
from itertools import combinations
from pathlib import Path

from agent_memory.app.db import DEFAULT_DB_PATH
from agent_memory.app.memory_store import MemoryStore
from agent_memory.app.models import EvolutionRequest, EvolutionResponse, Memory, PolicyEvaluationResponse, SearchRequest
from agent_memory.app.retriever import DEFAULT_SCORING_POLICY, MemoryRetriever
from agent_memory.app.utils import clamp01, json_loads_list, new_id, parse_datetime, to_iso, utc_now


class MemoryEvolver:
    def __init__(self,db_path: str | Path = DEFAULT_DB_PATH):
        self.store = MemoryStore(db_path)
        self.retriever = MemoryRetriever(db_path)

    def evolve_content(self,request: EvolutionRequest | None = None) -> EvolutionResponse:
        request = request or EvolutionRequest()
        response = EvolutionResponse()

        if request.archive_expired:
            archived,details = self.archive_expired(dry_run=request.dry_run)
            response.archived += archived
            response.details.extend(details)

        if request.merge_duplicates:
            merged,details = self.merge_duplicates(dry_run=request.dry_run)
            response.merged += merged
            response.archived += merged
            response.details.extend(details)

        if request.strengthen:
            strengthened,details = self.strengthen_useful(dry_run=request.dry_run)
            response.strengthened += strengthened
            response.details.extend(details)

        if request.decay:
            decayed,archived,details = self.decay_stale(dry_run=request.dry_run)
            response.decayed += decayed
            response.archived += archived
            response.details.extend(details)

        return response

    def archive_expired(self,dry_run: bool = False) -> tuple[int,list[str]]:
        now = to_iso(utc_now())
        with self.store._connect() as conn:
            rows = conn.execute(
                """
                SELECT id FROM memories
                WHERE COALESCE(status,'active') = 'active'
                  AND expires_at IS NOT NULL
                  AND expires_at <= ?
                """,
                (now,),
            ).fetchall()
        ids = [row["id"] for row in rows]
        if not dry_run:
            self.store.archive_memories(ids,note="expired by memory evolution")
        return len(ids),[f"archived expired memory {memory_id}" for memory_id in ids]

    def merge_duplicates(self,dry_run: bool = False) -> tuple[int,list[str]]:
        memories = [
            memory for memory in self.store.list_all(include_expired=False)
            if memory.status == "active"
        ]
        merged = 0
        details = []
        consumed = set()

        for left,right in combinations(memories,2):
            if left.id in consumed or right.id in consumed:
                continue
            if not same_merge_bucket(left,right):
                continue
            if memory_similarity(left,right) < 0.78:
                continue

            target,duplicate = choose_merge_target(left,right)
            consumed.add(duplicate.id)
            merged += 1
            details.append(f"merged duplicate {duplicate.id} into {target.id}")
            if dry_run:
                continue

            merged_content = merge_content(target,duplicate)
            self.store.update(
                target.id,
                memory_update_payload(
                    content=merged_content,
                    keywords=sorted(set(target.keywords) | set(duplicate.keywords)),
                    tags=sorted(set(target.tags) | set(duplicate.tags) | {"merged"}),
                    confidence=max(target.confidence,duplicate.confidence),
                    importance=clamp01(max(target.importance,duplicate.importance) + 0.05),
                    evolution_note=f"merged duplicate memory {duplicate.id}",
                ),
            )
            self.store.archive_memories(
                [duplicate.id],
                note=f"merged into {target.id}",
            )

        return merged,details

    def strengthen_useful(self,dry_run: bool = False) -> tuple[int,list[str]]:
        strengthened = 0
        details = []
        for memory in self.store.list_all(include_expired=False):
            if memory.status != "active":
                continue
            if memory.useful_count < 2 and memory.access_count < 5:
                continue
            new_importance = clamp01(memory.importance + min(0.2,0.03 * memory.useful_count + 0.01 * memory.access_count))
            new_confidence = clamp01(memory.confidence + min(0.1,0.02 * memory.useful_count))
            if new_importance == memory.importance and new_confidence == memory.confidence:
                continue
            strengthened += 1
            details.append(f"strengthened useful memory {memory.id}")
            if not dry_run:
                self.store.update(
                    memory.id,
                    memory_update_payload(
                        importance=new_importance,
                        confidence=new_confidence,
                        evolution_note="strengthened by retrieval usage",
                    ),
                )
        return strengthened,details

    def decay_stale(
            self,
            dry_run: bool = False,
            stale_days: int = 30,
            decay_rate: float = 0.08,
            archive_threshold: float = 0.12,
    ) -> tuple[int,int,list[str]]:
        now = utc_now()
        decayed = 0
        archived = 0
        details = []
        for memory in self.store.list_all(include_expired=False):
            if memory.status != "active":
                continue
            last_seen = memory.last_accessed_at or memory.updated_at
            if (now - last_seen).days < stale_days:
                continue
            if memory.type.value == "preference" and memory.importance >= 0.4:
                continue
            new_importance = clamp01(memory.importance - decay_rate)
            decayed += 1
            details.append(f"decayed stale memory {memory.id}")
            if dry_run:
                continue
            if new_importance <= archive_threshold:
                archived += self.store.archive_memories(
                    [memory.id],
                    note="archived after repeated decay",
                )
            else:
                self.store.update(
                    memory.id,
                    memory_update_payload(
                        importance=new_importance,
                        evolution_note="decayed by memory evolution",
                    ),
                )
        return decayed,archived,details

    def evaluate_policy(
            self,
            name: str,
            params: dict[str,float],
            promote_if_better: bool = False,
    ) -> PolicyEvaluationResponse:
        candidate = dict(DEFAULT_SCORING_POLICY)
        candidate.update({
            key: float(value)
            for key,value in params.items()
            if key in candidate
        })
        eval_score,summary = self.replay_policy(candidate)
        policy_id = self.save_policy_candidate(name,candidate,eval_score,summary)
        promoted = False
        if promote_if_better and eval_score >= self.active_policy_score():
            self.promote_policy(policy_id)
            promoted = True
        return PolicyEvaluationResponse(
            policy_id=policy_id,
            name=name,
            eval_score=round(eval_score,4),
            eval_summary=summary,
            promoted=promoted,
        )

    def replay_policy(self,policy: dict[str,float],limit: int = 200) -> tuple[float,str]:
        logs = self.load_retrieval_logs(limit=limit)
        if not logs:
            return 0.0,"no retrieval logs available"

        scores = []
        useful_hits = 0
        for log in logs:
            request = SearchRequest(
                query=log["query"],
                project_id=log["project_id"],
                session_id=log["session_id"],
                memory_types=None,
                top_k=5,
            )
            replay = self.retriever.search_with_policy(
                request,
                policy=policy,
                log=False,
                touch=False,
            )
            if not replay.results:
                scores.append(0.0)
                continue
            top = replay.results[0]
            value = top.score
            if int(log["used_for_context"] or 0) and top.memory.id in json_loads_list(log["result_ids_json"]):
                value += 3.0
                useful_hits += 1
            scores.append(value)

        avg = sum(scores) / max(len(scores),1)
        summary = f"logs={len(logs)}, avg_replay_score={avg:.4f}, useful_hits={useful_hits}"
        return avg,summary

    def load_retrieval_logs(self,limit: int = 200):
        with self.store._connect() as conn:
            return conn.execute(
                """
                SELECT * FROM memory_retrieval_logs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

    def active_policy_score(self) -> float:
        with self.store._connect() as conn:
            row = conn.execute(
                """
                SELECT eval_score FROM memory_policies
                WHERE status = 'active'
                ORDER BY promoted_at DESC, created_at DESC
                LIMIT 1
                """
            ).fetchone()
        return float(row["eval_score"] or 0.0) if row else 0.0

    def save_policy_candidate(
            self,
            name: str,
            params: dict[str,float],
            eval_score: float,
            summary: str,
    ) -> str:
        policy_id = new_id()
        now = to_iso(utc_now())
        with self.store._connect() as conn:
            conn.execute(
                """
                INSERT INTO memory_policies (
                    id,name,status,params_json,eval_score,eval_summary,created_at
                )
                VALUES (?, ?, 'candidate', ?, ?, ?, ?)
                """,
                (
                    policy_id,
                    name,
                    json.dumps(params,ensure_ascii=False,sort_keys=True),
                    eval_score,
                    summary,
                    now,
                ),
            )
            conn.commit()
        return policy_id

    def promote_policy(self,policy_id: str):
        now = to_iso(utc_now())
        with self.store._connect() as conn:
            conn.execute("UPDATE memory_policies SET status = 'retired' WHERE status = 'active'")
            conn.execute(
                """
                UPDATE memory_policies
                SET status = 'active', promoted_at = ?
                WHERE id = ?
                """,
                (now,policy_id),
            )
            conn.commit()


def memory_update_payload(**values):
    from agent_memory.app.models import MemoryUpdate

    allowed = {
        "content","keywords","tags","confidence","importance","evolution_note",
    }
    return MemoryUpdate(**{key: value for key,value in values.items() if key in allowed})


def same_merge_bucket(left: Memory,right: Memory) -> bool:
    return (
        left.type == right.type
        and left.scope == right.scope
        and left.project_id == right.project_id
        and left.session_id == right.session_id
    )


def memory_similarity(left: Memory,right: Memory) -> float:
    left_norm = normalize_content(left.content)
    right_norm = normalize_content(right.content)
    if left_norm == right_norm:
        return 1.0
    if left_norm in right_norm or right_norm in left_norm:
        return 0.9
    left_terms = set(left.keywords) | set(left.tags)
    right_terms = set(right.keywords) | set(right.tags)
    if not left_terms or not right_terms:
        return 0.0
    return len(left_terms & right_terms) / len(left_terms | right_terms)


def normalize_content(value: str) -> str:
    return re.sub(r"\s+"," ",str(value).strip().lower())


def choose_merge_target(left: Memory,right: Memory) -> tuple[Memory,Memory]:
    left_score = left.importance + left.confidence + left.access_count * 0.02 + left.useful_count * 0.05
    right_score = right.importance + right.confidence + right.access_count * 0.02 + right.useful_count * 0.05
    return (left,right) if left_score >= right_score else (right,left)


def merge_content(target: Memory,duplicate: Memory) -> str:
    target_content = target.content.strip()
    duplicate_content = duplicate.content.strip()
    if normalize_content(duplicate_content) in normalize_content(target_content):
        return target_content
    if normalize_content(target_content) in normalize_content(duplicate_content):
        return duplicate_content
    return target_content + "\n\nMerged note: " + duplicate_content
