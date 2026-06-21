from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class MemoryType(StrEnum):
    preference = "preference"
    project_state = "project_state"
    semantic_fact = "semantic_fact"
    procedural_memory = "procedural_memory"
    episodic_memory = "episodic_memory"
    working_memory = "working_memory"
    retrieved_knowledge = "retrieved_knowledge"


class MemoryScope(StrEnum):
    global_ = "global"
    project = "project"
    session = "session"


class MemoryStatus(StrEnum):
    active = "active"
    archived = "archived"


class MemoryBase(BaseModel):
    type: MemoryType
    scope: MemoryScope = MemoryScope.global_
    project_id: str | None = None
    session_id: str | None = None
    content: str
    keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    source: str | None = None
    confidence: float = Field(default=0.8,ge=0.0,le=1.0)
    importance: float = Field(default=0.5,ge=0.0,le=1.0)
    ttl_days: int | None = None
    expires_at: datetime | None = None


class MemoryCreate(MemoryBase):
    id: str | None = None


class MemoryUpdate(BaseModel):
    type: MemoryType | None = None
    scope: MemoryScope | None = None
    status: MemoryStatus | None = None
    project_id: str | None = None
    session_id: str | None = None
    content: str | None = None
    keywords: list[str] | None = None
    tags: list[str] | None = None
    source: str | None = None
    confidence: float | None = Field(default=None,ge=0.0,le=1.0)
    importance: float | None = Field(default=None,ge=0.0,le=1.0)
    ttl_days: int | None = None
    expires_at: datetime | None = None
    access_count: int | None = None
    useful_count: int | None = None
    last_accessed_at: datetime | None = None
    archived_at: datetime | None = None
    evolution_note: str | None = None


class Memory(MemoryBase):
    id: str
    status: MemoryStatus = MemoryStatus.active
    access_count: int = 0
    useful_count: int = 0
    last_accessed_at: datetime | None = None
    archived_at: datetime | None = None
    evolution_note: str | None = None
    created_at: datetime
    updated_at: datetime


class SearchRequest(BaseModel):
    query: str
    project_id: str | None = None
    session_id: str | None = None
    memory_types: list[MemoryType] | None = None
    keywords: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5,ge=1,le=50)


class SearchResult(BaseModel):
    memory: Memory
    score: float
    reasons: list[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    keywords: list[str]
    results: list[SearchResult]


class ExtractRequest(BaseModel):
    text: str
    project_id: str | None = None
    session_id: str | None = None


class ExtractResponse(BaseModel):
    candidates: list[MemoryCreate]


class ContextInjectRequest(SearchRequest):
    include_low_confidence: bool = False


class ContextInjectResponse(BaseModel):
    context: str
    memories: list[Memory]


class EvolutionRequest(BaseModel):
    merge_duplicates: bool = True
    decay: bool = True
    strengthen: bool = True
    archive_expired: bool = True
    dry_run: bool = False


class EvolutionResponse(BaseModel):
    merged: int = 0
    decayed: int = 0
    strengthened: int = 0
    archived: int = 0
    details: list[str] = Field(default_factory=list)


class PolicyCandidateRequest(BaseModel):
    name: str = "candidate"
    params: dict[str,float]
    promote_if_better: bool = False


class PolicyEvaluationResponse(BaseModel):
    policy_id: str
    name: str
    eval_score: float
    eval_summary: str
    promoted: bool = False


def model_to_jsonable(model: BaseModel) -> dict[str,Any]:
    return model.model_dump(mode="json")
