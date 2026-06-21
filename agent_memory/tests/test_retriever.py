import tempfile
import unittest
from pathlib import Path

from agent_memory.app.memory_store import MemoryStore
from agent_memory.app.models import MemoryCreate, MemoryScope, MemoryType, SearchRequest
from agent_memory.app.retriever import MemoryRetriever


class RetrieverTest(unittest.TestCase):
    def db_path(self,tmp: str) -> Path:
        return Path(tmp) / "memory.db"

    def test_keyword_retrieval(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(self.db_path(tmp))
            store.create(MemoryCreate(
                type=MemoryType.project_state,
                scope=MemoryScope.project,
                project_id="p1",
                content="Project context: this repo uses FastAPI and SQLite.",
                keywords=["fastapi","sqlite"],
                tags=["backend"],
            ))

            retriever = MemoryRetriever(self.db_path(tmp))
            results = retriever.search(SearchRequest(query="FastAPI SQLite",project_id="p1"))
            self.assertTrue(results.results)
            self.assertEqual(results.results[0].memory.project_id,"p1")

    def test_project_id_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(self.db_path(tmp))
            store.create(MemoryCreate(
                type=MemoryType.project_state,
                scope=MemoryScope.project,
                project_id="project-a",
                content="Project A uses SQLite.",
                keywords=["sqlite"],
            ))
            store.create(MemoryCreate(
                type=MemoryType.project_state,
                scope=MemoryScope.project,
                project_id="project-b",
                content="Project B uses Postgres.",
                keywords=["postgres"],
            ))

            retriever = MemoryRetriever(self.db_path(tmp))
            results = retriever.search(SearchRequest(
                query="database sqlite postgres",
                project_id="project-a",
            ))
            ids = {item.memory.project_id for item in results.results}
            self.assertEqual(ids,{"project-a"})

    def test_lora_iters_overfit_hits_procedural_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(self.db_path(tmp))
            store.create(MemoryCreate(
                type=MemoryType.procedural_memory,
                scope=MemoryScope.project,
                project_id="mlx-lora",
                content="小数据集 LoRA 微调时，iters 不宜太大，避免过拟合；先用 100 到 150 步。",
                keywords=["lora","iters","过拟合","微调"],
                tags=["training","workflow"],
                confidence=0.95,
                importance=0.9,
            ))

            retriever = MemoryRetriever(self.db_path(tmp))
            results = retriever.search(SearchRequest(
                query="LoRA iters 太大为什么会过拟合，应该怎么做",
                project_id="mlx-lora",
            ))
            self.assertTrue(results.results)
            self.assertEqual(results.results[0].memory.type,MemoryType.procedural_memory)


if __name__ == "__main__":
    unittest.main()
