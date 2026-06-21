from agent_memory.app.models import MemoryCreate, MemoryScope, MemoryType
from agent_memory.app.utils import extract_keywords


def extract_memories_from_text(
        text: str,
        project_id: str | None = None,
        session_id: str | None = None,
) -> list[MemoryCreate]:
    source = str(text or "").strip()
    if not source:
        return []

    candidates: list[MemoryCreate] = []

    if contains_any(source,["以后","从现在开始","以后回答"]):
        candidates.append(memory(
            MemoryType.preference,
            MemoryScope.global_,
            source,
            project_id=None,
            session_id=None,
            tags=["preference"],
            confidence=0.75,
            importance=0.8,
        ))

    if contains_any(source,["记住","保存一下","加入记忆"]):
        candidates.append(memory(
            MemoryType.semantic_fact,
            MemoryScope.project if project_id else MemoryScope.global_,
            source,
            project_id=project_id,
            session_id=None,
            tags=["remembered"],
            confidence=0.8,
            importance=0.7,
        ))

    if contains_any(source,["这个项目","当前项目","仓库使用","项目使用"]):
        candidates.append(memory(
            MemoryType.project_state,
            MemoryScope.project,
            source,
            project_id=project_id,
            session_id=None,
            tags=["project"],
            confidence=0.85,
            importance=0.75,
        ))

    if contains_any(source,["每次都要","流程","先","再","应该","避免"]):
        candidates.append(memory(
            MemoryType.procedural_memory,
            MemoryScope.project if project_id else MemoryScope.global_,
            source,
            project_id=project_id,
            session_id=None,
            tags=["workflow"],
            confidence=0.78,
            importance=0.8,
        ))

    if contains_any(source,["今天调试了","刚才解决了","这次发现"]):
        candidates.append(memory(
            MemoryType.episodic_memory,
            MemoryScope.session if session_id else MemoryScope.project,
            source,
            project_id=project_id,
            session_id=session_id,
            tags=["episode"],
            confidence=0.75,
            importance=0.55,
        ))

    if contains_any(source,["总结一下当前会话","当前会话总结","会话摘要"]):
        candidates.append(memory(
            MemoryType.working_memory,
            MemoryScope.session,
            source,
            project_id=project_id,
            session_id=session_id,
            tags=["working-summary"],
            confidence=0.75,
            importance=0.6,
            ttl_days=7,
        ))

    return dedupe_candidates(candidates)


def contains_any(text: str,patterns: list[str]) -> bool:
    lower = text.lower()
    return any(pattern.lower() in lower for pattern in patterns)


def memory(
        memory_type: MemoryType,
        scope: MemoryScope,
        content: str,
        project_id: str | None,
        session_id: str | None,
        tags: list[str],
        confidence: float,
        importance: float,
        ttl_days: int | None = None,
) -> MemoryCreate:
    return MemoryCreate(
        type=memory_type,
        scope=scope,
        project_id=project_id if scope in {MemoryScope.project,MemoryScope.session} else None,
        session_id=session_id if scope == MemoryScope.session else None,
        content=content,
        keywords=extract_keywords(content),
        tags=tags,
        confidence=confidence,
        importance=importance,
        ttl_days=ttl_days,
    )


def dedupe_candidates(candidates: list[MemoryCreate]) -> list[MemoryCreate]:
    seen = set()
    output = []
    for candidate in candidates:
        key = (candidate.type.value,candidate.scope.value,candidate.content)
        if key in seen:
            continue
        seen.add(key)
        output.append(candidate)
    return output

