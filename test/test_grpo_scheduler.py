import json

from scripts.build_grpo_groups import build_visible_candidate
from trainer.grpo_scheduler import count_active_generation_jsonl


def write_jsonl(path,rows):
    with path.open("w",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False) + "\n")


def test_count_active_generation_jsonl_counts_latest_generation(tmp_path):
    path = tmp_path / "samples.jsonl"
    write_jsonl(
        path,
        [{"skill_generation": 0} for _ in range(10)]
        + [{"skill_generation": 1} for _ in range(5)],
    )

    assert count_active_generation_jsonl(path) == 5


def test_count_active_generation_jsonl_defaults_missing_generation_to_zero(tmp_path):
    path = tmp_path / "samples.jsonl"
    write_jsonl(path,[{},{"skill_generation": 2},{"skill_generation": 2}])

    assert count_active_generation_jsonl(path) == 2


class FakeJudgeClient:
    def chat(self,system_prompt: str,user_prompt: str,temperature: float = 0):
        return json.dumps({
            "reward": 1,
            "confidence": 0.9,
            "reason": "direct ok",
        })


def test_visible_candidate_uses_direct_reward_and_preserves_next_state():
    sample = {
        "turn_id": 1,
        "conversation_id": "conv",
        "turn_index": 1,
        "user_message": "question",
        "prompt_text": "prompt",
        "assistant_response": "answer",
        "prompt_token_ids": [1,2],
        "completion_token_ids": [3],
        "old_token_logprobs": [-0.1],
        "response_loss_mask": [0.0],
        "has_next_state": True,
        "exclude": True,
        "reward": -1.0,
        "judge_reason": "next-state failed",
        "judge_confidence": 0.8,
        "adapter_version": "adapter",
        "skill_generation": 4,
    }

    candidate = build_visible_candidate(
        sample=sample,
        model=None,
        tokenizer=None,
        judge_client=FakeJudgeClient(),
        judge_votes=1,
        visible_temperature=1.0,
        min_confidence=0.5,
    )

    assert candidate["reward_source"] == "prm_direct"
    assert candidate["reward"] == 1.0
    assert candidate["judge_reason"].startswith("direct judge")
    assert candidate["next_state_reward"] == -1.0
    assert candidate["next_state_judge_reason"] == "next-state failed"
    assert candidate["next_state_judge_confidence"] == 0.8
    assert candidate["exclude"] is False
    assert candidate["exclude_reason"] is None
    assert candidate["response_loss_mask"] == [1.0]
