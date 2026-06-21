from fastapi import FastAPI, HTTPException

from agent_memory.app.db import init_db
from agent_memory.app.evolver import MemoryEvolver
from agent_memory.app.extractor import extract_memories_from_text
from agent_memory.app.injector import ContextInjector
from agent_memory.app.memory_store import MemoryNotFound, MemoryStore
from agent_memory.app.models import (
    ContextInjectRequest,
    ContextInjectResponse,
    ExtractRequest,
    ExtractResponse,
    EvolutionRequest,
    EvolutionResponse,
    Memory,
    MemoryCreate,
    MemoryUpdate,
    PolicyCandidateRequest,
    PolicyEvaluationResponse,
    SearchRequest,
    SearchResponse,
)
from agent_memory.app.retriever import MemoryRetriever


app = FastAPI(title="Agent Memory",version="0.1.0")
store = MemoryStore()
retriever = MemoryRetriever()
injector = ContextInjector()
evolver = MemoryEvolver()


@app.on_event("startup")
def startup():
    init_db()


@app.post("/memories",response_model=Memory)
def create_memory(memory: MemoryCreate):
    return store.create(memory)


@app.get("/memories/{memory_id}",response_model=Memory)
def get_memory(memory_id: str):
    memory = store.get(memory_id)
    if memory is None:
        raise HTTPException(status_code=404,detail="memory not found")
    return memory


@app.post("/memories/search",response_model=SearchResponse)
def search_memories(request: SearchRequest):
    return retriever.search(request)


@app.patch("/memories/{memory_id}",response_model=Memory)
def update_memory(memory_id: str,update: MemoryUpdate):
    try:
        return store.update(memory_id,update)
    except MemoryNotFound:
        raise HTTPException(status_code=404,detail="memory not found") from None


@app.delete("/memories/{memory_id}")
def delete_memory(memory_id: str):
    deleted = store.delete(memory_id)
    if not deleted:
        raise HTTPException(status_code=404,detail="memory not found")
    return {"deleted": True}


@app.post("/memories/extract",response_model=ExtractResponse)
def extract_memories(request: ExtractRequest):
    return ExtractResponse(
        candidates=extract_memories_from_text(
            request.text,
            project_id=request.project_id,
            session_id=request.session_id,
        )
    )


@app.post("/context/inject",response_model=ContextInjectResponse)
def inject_context(request: ContextInjectRequest):
    return injector.inject(request)


@app.post("/memories/evolve",response_model=EvolutionResponse)
def evolve_memories(request: EvolutionRequest):
    return evolver.evolve_content(request)


@app.post("/memory-policies/evaluate",response_model=PolicyEvaluationResponse)
def evaluate_memory_policy(request: PolicyCandidateRequest):
    return evolver.evaluate_policy(
        name=request.name,
        params=request.params,
        promote_if_better=request.promote_if_better,
    )
