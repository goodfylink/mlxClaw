import tempfile
import unittest
from pathlib import Path

from agent_memory.app.memory_store import MemoryStore
from agent_memory.app.models import MemoryCreate, MemoryScope, MemoryType
from agent_memory.app.search_cache import SearchMemoryCache


class SearchMemoryCacheTest(unittest.TestCase):
    def db_path(self,tmp: str) -> Path:
        return Path(tmp) / "memory.db"

    def test_lookup_uses_supported_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self.db_path(tmp)
            store = MemoryStore(db)
            store.create(MemoryCreate(
                type=MemoryType.retrieved_knowledge,
                scope=MemoryScope.project,
                project_id="p1",
                content=(
                    "Retrieved knowledge for query: SQLite FTS5. "
                    "SQLite FTS5 is a built-in full-text search extension."
                ),
                keywords=["sqlite","fts5","full-text","search"],
                tags=["retrieved","search-cache"],
                confidence=0.9,
                importance=0.8,
            ))

            cache = SearchMemoryCache(db)
            supported,context,results,support = cache.lookup(
                query="SQLite FTS5 full-text search",
                project_id="p1",
                min_score=4.0,
                min_confidence=0.6,
                min_keyword_coverage=0.3,
            )

            self.assertTrue(supported,support)
            self.assertIn("[memory 1]",context)
            self.assertEqual(results[0].memory.type,MemoryType.retrieved_knowledge)

    def test_save_search_results_as_retrieved_knowledge(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self.db_path(tmp)
            cache = SearchMemoryCache(db)
            memory = cache.save_search_results(
                query="FastAPI docs",
                project_id="p1",
                results=[
                    {
                        "title": "FastAPI",
                        "url": "https://fastapi.tiangolo.com/",
                        "snippet": "FastAPI is a modern web framework for building APIs.",
                    }
                ],
                ttl_days=7,
            )

            self.assertIsNotNone(memory)
            self.assertEqual(memory.type,MemoryType.retrieved_knowledge)
            self.assertEqual(memory.project_id,"p1")
            self.assertIn("FastAPI",memory.content)
            self.assertIsNotNone(memory.expires_at)


if __name__ == "__main__":
    unittest.main()
