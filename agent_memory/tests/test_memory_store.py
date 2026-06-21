import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from agent_memory.app.memory_store import MemoryStore
from agent_memory.app.models import MemoryCreate, MemoryScope, MemoryType, SearchRequest
from agent_memory.app.retriever import MemoryRetriever
from agent_memory.app.utils import utc_now


class MemoryStoreTest(unittest.TestCase):
    def db_path(self,tmp: str) -> Path:
        return Path(tmp) / "memory.db"

    def test_create_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(self.db_path(tmp))
            memory = store.create(MemoryCreate(
                type=MemoryType.preference,
                scope=MemoryScope.global_,
                content="User prefers concise Chinese explanations.",
                keywords=["chinese","concise"],
                tags=["style"],
            ))

            loaded = store.get(memory.id)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.content,"User prefers concise Chinese explanations.")
            self.assertIn("concise",loaded.keywords)

    def test_ttl_expired_memory_not_returned(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(self.db_path(tmp))
            store.create(MemoryCreate(
                type=MemoryType.working_memory,
                scope=MemoryScope.session,
                session_id="s1",
                content="Working summary: temporary session context.",
                keywords=["temporary"],
                ttl_days=1,
                expires_at=utc_now() - timedelta(days=1),
            ))

            retriever = MemoryRetriever(self.db_path(tmp))
            results = retriever.search(SearchRequest(
                query="temporary session context",
                session_id="s1",
            ))
            self.assertEqual(results.results,[])

    def test_preference_can_be_retrieved(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(self.db_path(tmp))
            store.create(MemoryCreate(
                type=MemoryType.preference,
                scope=MemoryScope.global_,
                content="以后回答都用简洁中文解释。",
                keywords=["中文","简洁","回答方式"],
                tags=["style"],
                importance=0.9,
            ))

            retriever = MemoryRetriever(self.db_path(tmp))
            results = retriever.search(SearchRequest(query="以后回答方式用什么风格"))
            self.assertTrue(results.results)
            self.assertEqual(results.results[0].memory.type,MemoryType.preference)


if __name__ == "__main__":
    unittest.main()

