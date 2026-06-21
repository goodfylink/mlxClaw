import tempfile
import unittest
from pathlib import Path

from skill_runtime.skill_evolver import (
    normalize_proposals,
    parse_evolver_output,
)
from skill_runtime.skill_manager import SkillManager
from skill_runtime.skill_selector import parse_skill_selection
from storage.trajectory_store import TrajectoryStore


class SkillEvolutionTest(unittest.TestCase):
    def test_parse_evolver_output_strips_markdown_fence(self):
        raw = """```json
[
  {
    "name": "verify-file-before-editing",
    "description": "Use before editing user-provided paths.",
    "content": "# Verify\\nCheck the file first.",
    "category": "coding"
  }
]
```"""
        parsed = parse_evolver_output(raw)
        self.assertEqual(parsed[0]["name"],"verify-file-before-editing")

    def test_normalize_proposals_limits_and_repairs_names(self):
        proposals = [
            {
                "name": "bad name!",
                "description": "Use when a bad name appears.",
                "content": "# Rule\nDo the thing.",
                "category": "unknown",
            },
            {
                "name": "",
                "description": "Use when the name is missing.",
                "content": "# Rule\nDo another thing.",
                "category": "coding",
            },
            {
                "name": "too-many",
                "description": "Use when over the limit.",
                "content": "# Rule\nShould be dropped.",
                "category": "coding",
            },
        ]
        normalized = normalize_proposals(
            proposals,
            existing_skill_names=["bad-name"],
            categories=["general","coding"],
            max_new_skills=2,
        )

        self.assertEqual(len(normalized),2)
        self.assertEqual(normalized[0]["name"],"dyn-001")
        self.assertEqual(normalized[0]["category"],"general")
        self.assertEqual(normalized[1]["name"],"dyn-002")
        self.assertEqual(normalized[1]["category"],"coding")

    def test_skill_manager_persists_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SkillManager(Path(tmp))
            self.assertEqual(manager.generation,0)
            added = manager.add_skills([
                {
                    "name": "avoid-empty-answers",
                    "description": "Use when an answer could be empty.",
                    "content": "# Avoid Empty Answers\nGive a concrete answer.",
                    "category": "general",
                }
            ])

            self.assertEqual(len(added),1)
            self.assertEqual(manager.generation,1)
            reloaded = SkillManager(Path(tmp))
            self.assertEqual(reloaded.generation,1)

    def test_skill_manager_retrieve_does_not_keyword_match_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            manager = SkillManager(Path(tmp))
            manager.add_skills([
                {
                    "name": "general-rule",
                    "description": "Use generally.",
                    "content": "# General\nUse generally.",
                    "category": "general",
                },
                {
                    "name": "search-effectively",
                    "description": "Use when search is useful.",
                    "content": "# Search\nSearch well.",
                    "category": "research",
                },
            ])

            selected = manager.retrieve("请搜索最新官方文档",top_k=3)
            self.assertEqual([skill.name for skill in selected],["general-rule"])
            by_name = manager.skills_by_names(["search-effectively"],top_k=3)
            self.assertEqual([skill.name for skill in by_name],["search-effectively"])

    def test_parse_skill_selection_accepts_json_array_and_object(self):
        self.assertEqual(
            parse_skill_selection('```json\n["search-effectively"]\n```'),
            ["search-effectively"],
        )
        self.assertEqual(
            parse_skill_selection('{"skills": ["debug-systematically"]}'),
            ["debug-systematically"],
        )

    def test_store_marks_evolved_and_stale_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TrajectoryStore(Path(tmp) / "trajectory.db")
            store.create_pending_turn(
                conversation_id="c1",
                user_message="u1",
                prompt_text="p1",
                assistant_response="a1",
                prompt_token_ids=[1],
                completion_token_ids=[2],
                old_token_logprobs=[-0.1],
                adapter_version="base",
                model_name="m",
                skill_generation=0,
            )
            pending = store.get_latest_pending_turn("c1")
            store.update_turn_with_next_state(
                turn_id=pending["id"],
                next_user_message="bad",
                label="failed",
                reward=-1,
                reason="wrong",
                confidence=0.9,
            )
            store.mark_turn_skill_evolved(pending["id"])

            store.create_pending_turn(
                conversation_id="c1",
                user_message="u2",
                prompt_text="p2",
                assistant_response="a2",
                prompt_token_ids=[1],
                completion_token_ids=[2],
                old_token_logprobs=[-0.1],
                adapter_version="base",
                model_name="m",
                skill_generation=0,
            )

            stale_count = store.mark_stale_pending_before_generation(1)
            self.assertEqual(stale_count,1)
            self.assertIsNone(store.get_latest_pending_turn("c1"))
            self.assertEqual(store.load_training_turns(),[])


if __name__ == "__main__":
    unittest.main()
