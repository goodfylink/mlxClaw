from pathlib import Path

from agent_memory.app.db import DEFAULT_DB_PATH
from agent_memory.app.models import ContextInjectRequest, ContextInjectResponse, Memory, MemoryType, SearchRequest
from agent_memory.app.retriever import MemoryRetriever
from agent_memory.app.utils import memory_is_expired


class ContextInjector:
    def __init__(self,db_path: str | Path = DEFAULT_DB_PATH):
        self.retriever = MemoryRetriever(db_path)

    def inject(self,request: ContextInjectRequest) -> ContextInjectResponse:
        search = self.retriever.search(SearchRequest(**request.model_dump()))
        memories = []
        for result in search.results:
            memory = result.memory
            if memory_is_expired(memory.expires_at):
                continue
            if memory.confidence < 0.5 and not request.include_low_confidence:
                continue
            if memory.type == MemoryType.project_state and request.project_id:
                if memory.project_id != request.project_id:
                    continue
            if memory.type == MemoryType.working_memory:
                if not request.session_id or memory.session_id != request.session_id:
                    continue
            memories.append(memory)
            if len(memories) >= request.top_k:
                break

        memories.sort(key=inject_priority,reverse=True)
        return ContextInjectResponse(
            context=format_memory_context(memories[:request.top_k]),
            memories=memories[:request.top_k],
        )


def inject_priority(memory: Memory) -> tuple[float,float,float]:
    type_priority = {
        MemoryType.preference: 5,
        MemoryType.project_state: 4,
        MemoryType.procedural_memory: 3,
        MemoryType.semantic_fact: 2,
        MemoryType.retrieved_knowledge: 2,
        MemoryType.working_memory: 1,
        MemoryType.episodic_memory: 1,
    }
    return (
        float(type_priority.get(memory.type,0)),
        memory.importance,
        memory.confidence,
    )


def format_memory_context(memories: list[Memory]) -> str:
    if not memories:
        return "[Relevant Memories]\nNone."
    lines = ["[Relevant Memories]"]
    for index,memory in enumerate(memories,1):
        lines.append(f"{index}. type={memory.type.value}, confidence={memory.confidence:.2f}")
        lines.append(f"   {memory.content}")
    return "\n".join(lines)

