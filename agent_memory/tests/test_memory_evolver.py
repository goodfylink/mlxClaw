import tempfile
import unittest
from pathlib import Path

from agent_memory.app.evolver import MemoryEvolver
from agent_memory.app.memory_store import MemoryStore
from agent_memory.app.models import EvolutionRequest, MemoryCreate, MemoryScope, MemoryType, SearchRequest
from agent_memory.app.retriever import MemoryRetriever


class MemoryEvolverTest(unittest.TestCase):
    def db_path(self,tmp: str) -> Path:
        return Path(tmp) / "memory.db"

    def test_merge_duplicate_memories_archives_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self.db_path(tmp)
            store = MemoryStore(db)
            first = store.create(MemoryCreate(
                type=MemoryType.semantic_fact,
                scope=MemoryScope.project,
                project_id="p1",
                content="Staging server is unstable.",
                keywords=["staging","server","unstable"],
                tags=["infra"],
                confidence=0.8,
                importance=0.5,
            ))
            second = store.create(MemoryCreate(
                type=MemoryType.semantic_fact,
                scope=MemoryScope.project,
                project_id="p1",
                content="Staging server is unstable.",
                keywords=["staging","server","unstable"],
                tags=["infra"],
                confidence=0.9,
                importance=0.7,
            ))

            report = MemoryEvolver(db).evolve_content(EvolutionRequest(
                merge_duplicates=True,
                decay=False,
                strengthen=False,
                archive_expired=False,
            ))

            self.assertEqual(report.merged,1)
            active_ids = {memory.id for memory in store.list_all()}
            self.assertEqual(len(active_ids),1)
            self.assertTrue({first.id,second.id} & active_ids)

    def test_strengthen_memory_after_retrieval_usage(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self.db_path(tmp)
            store = MemoryStore(db)
            memory = store.create(MemoryCreate(
                type=MemoryType.procedural_memory,
                scope=MemoryScope.project,
                project_id="p1",
                content="Run pytest before committing.",
                keywords=["pytest","committing"],
                tags=["workflow"],
                confidence=0.7,
                importance=0.4,
            ))
            store.touch_memories([memory.id],useful=True)
            store.touch_memories([memory.id],useful=True)

            report = MemoryEvolver(db).evolve_content(EvolutionRequest(
                merge_duplicates=False,
                decay=False,
                strengthen=True,
                archive_expired=False,
            ))

            updated = store.get(memory.id)
            self.assertEqual(report.strengthened,1)
            self.assertGreater(updated.importance,0.4)
            self.assertGreater(updated.confidence,0.7)

    def test_policy_candidate_can_promote_after_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self.db_path(tmp)
            store = MemoryStore(db)
            store.create(MemoryCreate(
                type=MemoryType.retrieved_knowledge,
                scope=MemoryScope.project,
                project_id="p1",
                content="SQLite FTS5 supports full-text search.",
                keywords=["sqlite","fts5","search"],
                tags=["retrieved"],
                confidence=0.9,
                importance=0.8,
            ))
            retriever = MemoryRetriever(db)
            retriever.search(SearchRequest(query="SQLite FTS5 search",project_id="p1"))

            result = MemoryEvolver(db).evaluate_policy(
                name="keyword-heavy",
                params={"keyword_weight": 3.0, "tag_weight": 2.0},
                promote_if_better=True,
            )

            self.assertTrue(result.promoted)
            self.assertGreater(result.eval_score,0.0)


if __name__ == "__main__":
    unittest.main()
