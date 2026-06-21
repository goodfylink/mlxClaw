from collections import Counter

from judge.next_state_judge import (
    JUDGE_SYSTEM_PROMPT,
    build_judge_prompt,
    parse_judge_output,
)
from runtime_config import load_config


class PRMScorer:
    def __init__(
            self,
            judge_client,
            votes: int | None = None,
            judge_temperature: float | None = None,
            positive_threshold: float = 0.5,
            negative_threshold: float = -0.5,
    ):
        judge_config = load_config()["judge"]
        votes = int(judge_config.get("votes",3)) if votes is None else votes
        judge_temperature = (
            float(judge_config.get("temperature",0.2))
            if judge_temperature is None
            else judge_temperature
        )

        if votes < 1:
            raise ValueError("votes 必须 >= 1")

        self.judge_client = judge_client
        self.votes = votes
        self.judge_temperature = judge_temperature
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold

    def score_next_state(
            self,
            prev_user_message: str,
            assistant_response: str,
            next_user_message: str,
    ) -> dict:
        user_prompt = build_judge_prompt(
            prev_user_message=prev_user_message,
            assistant_response=assistant_response,
            next_user_message=next_user_message,
        )

        vote_results = []
        for vote_index in range(1,self.votes + 1):
            try:
                raw = self.judge_client.chat(
                    system_prompt=JUDGE_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    temperature=self.judge_temperature,
                )
                parsed = parse_judge_output(raw)
            except Exception as exc:
                parsed = {
                    "label": "neutral",
                    "reward": 0,
                    "confidence": 0.0,
                    "reason": f"vote {vote_index} judge 调用失败：{exc}",
                    "judge_error": True,
                }
            else:
                parsed["judge_error"] = False

            parsed["vote_index"] = vote_index
            vote_results.append(parsed)

        valid_vote_results = [
            vote for vote in vote_results if not vote.get("judge_error",False)
        ]
        decision_vote_results = valid_vote_results or vote_results
        rewards = [int(vote["reward"]) for vote in decision_vote_results]
        avg_reward = sum(rewards) / len(rewards)

        majority_reward = self._majority_reward(rewards)
        if majority_reward is not None:
            final_reward = majority_reward
        elif avg_reward >= self.positive_threshold:
            final_reward = 1
        elif avg_reward <= self.negative_threshold:
            final_reward = -1
        else:
            final_reward = 0

        label = self._final_label(decision_vote_results,final_reward)
        confidence = self._confidence(decision_vote_results,final_reward)
        reason = self._reason(vote_results,avg_reward,final_reward)

        return {
            "label": label,
            "reward": float(final_reward),
            "confidence": confidence,
            "reason": reason,
            "votes": vote_results,
            "reward_votes": [int(vote["reward"]) for vote in vote_results],
            "decision_reward_votes": rewards,
            "reward_average": avg_reward,
            "judge_error_count": len(vote_results) - len(valid_vote_results),
            "all_votes_failed": not valid_vote_results,
        }

    def _majority_reward(self,rewards: list[int]) -> int | None:
        counts = Counter(rewards)
        reward,count = counts.most_common(1)[0]
        if count > len(rewards) / 2:
            return reward

        return None

    def _final_label(self,vote_results: list[dict],final_reward: int) -> str:
        matching = [
            vote["label"]
            for vote in vote_results
            if int(vote["reward"]) == final_reward
        ]
        labels = matching or [vote["label"] for vote in vote_results]
        return Counter(labels).most_common(1)[0][0]

    def _confidence(self,vote_results: list[dict],final_reward: int) -> float:
        confidences = [float(vote.get("confidence",0.0)) for vote in vote_results]
        avg_confidence = sum(confidences) / len(confidences)
        agreement = sum(
            1 for vote in vote_results if int(vote["reward"]) == final_reward
        ) / len(vote_results)
        return round(avg_confidence * agreement,4)

    def _reason(
            self,
            vote_results: list[dict],
            avg_reward: float,
            final_reward: int,
    ) -> str:
        rewards = [int(vote["reward"]) for vote in vote_results]
        vote_reasons = [
            f"vote{vote['vote_index']}={vote['reward']}({vote['label']}): "
            f"{vote['reason']}"
            for vote in vote_results
        ]
        return (
            f"PRM 多票评分 rewards={rewards}, "
            f"avg={avg_reward:.3f}, final={final_reward}. "
            + " | ".join(vote_reasons)
        )
