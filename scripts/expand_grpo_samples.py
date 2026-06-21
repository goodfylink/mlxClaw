import argparse
import json
import math
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from trainer.data_formatter import (
    clean_float,
    clean_float_list,
    response_loss_mask,
    sample_exclusion,
    sanitize_grpo_sample,
    token_training_vectors,
)
from runtime_config import load_config
INPUT_FILE = ROOT_DIR / "data_rl/grpo_groups.jsonl"
OUTPUT_FILE = ROOT_DIR / "data_rl/grpo_samples.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    with path.open("r",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def write_jsonl(path: Path,rows: list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False) + "\n")


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def validate_candidate(candidate: dict):
    completion_token_ids = candidate.get("completion_token_ids")
    old_token_logprobs = candidate.get("old_token_logprobs")

    if not isinstance(completion_token_ids,list) or not completion_token_ids:
        raise ValueError(f"候选缺少 completion_token_ids: {candidate.get('candidate_id')}")

    if not isinstance(old_token_logprobs,list):
        raise ValueError(f"候选缺少 old_token_logprobs: {candidate.get('candidate_id')}")

    if len(completion_token_ids) != len(old_token_logprobs):
        raise ValueError(
            "completion_token_ids 和 old_token_logprobs 长度不一致: "
            f"{candidate.get('candidate_id')}"
        )

    clean_float_list(old_token_logprobs,length=len(completion_token_ids))


def reward_stats(rewards: list[float]) -> tuple[float,float]:
    rewards = [clean_float(reward) for reward in rewards]
    mean = sum(rewards) / len(rewards)
    variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    return clean_float(mean), clean_float(math.sqrt(variance))


def expand_groups(
        groups: list[dict],
        normalize: bool = True,
        min_confidence: float = 0.5,
) -> list[dict]:
    samples = []

    for group in groups:
        candidates = group.get("candidates") or []
        if len(candidates) < 2:
            raise ValueError(f"group 至少需要 2 个候选: {group.get('group_id')}")

        candidates = [sanitize_grpo_sample(candidate) for candidate in candidates]
        rewards = [clean_float(candidate.get("reward",0.0)) for candidate in candidates]
        mean, std = reward_stats(rewards)

        for candidate,reward in zip(candidates,rewards):
            validate_candidate(candidate)

            advantage = reward - mean
            if normalize and std > 1e-8:
                advantage = advantage / std

            completion_len = len(candidate["completion_token_ids"])
            has_next_state = bool(candidate.get("has_next_state",True))
            confidence = clean_float(candidate.get("judge_confidence"))
            exclude,exclude_reason = sample_exclusion(
                has_next_state=has_next_state,
                reward=reward,
                confidence=confidence if has_next_state else None,
                min_confidence=min_confidence,
                explicit_exclude=bool(candidate.get("exclude",False)),
            )
            candidate_response_loss_mask = clean_float_list(
                candidate.get(
                    "response_loss_mask",
                    response_loss_mask(
                        completion_len=completion_len,
                        has_next_state=has_next_state,
                        reward=reward,
                        confidence=confidence if has_next_state else None,
                        min_confidence=min_confidence,
                    ),
                ),
                length=completion_len,
            )
            if exclude:
                candidate_response_loss_mask = [0.0] * completion_len
            loss_mask,token_advantages = token_training_vectors(
                prompt_len=len(candidate["prompt_token_ids"]),
                completion_len=completion_len,
                response_mask=candidate_response_loss_mask,
                advantage=advantage,
            )

            sample = {
                "sample_id": f"{group['group_id']}::{candidate['candidate_id']}",
                "group_id": group["group_id"],
                "candidate_id": candidate["candidate_id"],

                "question": candidate["question"],
                "prompt_text": candidate["prompt_text"],
                "response": candidate["response"],

                "prompt_token_ids": candidate["prompt_token_ids"],
                "completion_token_ids": candidate["completion_token_ids"],
                "old_token_logprobs": candidate["old_token_logprobs"],

                "reward": reward,
                "advantage": clean_float(advantage),
                "loss_mask": loss_mask,
                "response_loss_mask": candidate_response_loss_mask,
                "token_advantages": token_advantages,
                "exclude": exclude,
                "exclude_reason": exclude_reason or candidate.get("exclude_reason"),
                "has_next_state": has_next_state,
                "group_reward_mean": mean,
                "group_reward_std": std,
                "group_size": len(candidates),

                "visible_to_user": candidate.get("visible_to_user",False),
                "reward_source": candidate.get("reward_source"),
                "judge_reason": candidate.get("judge_reason"),
                "judge_confidence": confidence,
                "next_state_reward": candidate.get("next_state_reward"),
                "next_state_judge_reason": candidate.get("next_state_judge_reason"),
                "next_state_judge_confidence": candidate.get(
                    "next_state_judge_confidence"
                ),

                "adapter_version": candidate.get("adapter_version"),
                "search_used": bool(candidate.get("search_used",False)),
                "search_query": candidate.get("search_query"),
                "search_context": candidate.get("search_context"),
                "search_results": candidate.get("search_results") or [],
                "search_error": candidate.get("search_error"),
                "search_decision_reason": candidate.get("search_decision_reason"),
                "skill_generation": int(candidate.get("skill_generation") or 0),
                "active_skill_names": candidate.get("active_skill_names") or [],
                "source_turn_id": candidate.get("turn_id",group.get("source_turn_id")),
                "source_conversation_id": candidate.get(
                    "conversation_id",
                    group.get("source_conversation_id"),
                ),
                "source_turn_index": candidate.get(
                    "turn_index",
                    group.get("source_turn_index"),
                ),
            }
            samples.append(sample)

    return samples


def parse_args():
    config = load_config()
    judge_config = config["judge"]
    parser = argparse.ArgumentParser(
        description="计算 group advantage，并把 grpo_groups.jsonl 展开成 grpo_samples.jsonl。"
    )
    parser.add_argument("--input",type=Path,default=INPUT_FILE)
    parser.add_argument("--output",type=Path,default=OUTPUT_FILE)
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="只使用 reward - group_mean，不除以 group std。",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=float(judge_config.get("min_confidence",0.5)),
        help="低于该 judge confidence 的样本 loss_mask=0。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_file = resolve_path(args.input)
    output_file = resolve_path(args.output)

    groups = read_jsonl(input_file)
    samples = expand_groups(
        groups,
        normalize=not args.no_normalize,
        min_confidence=args.min_confidence,
    )
    write_jsonl(output_file,samples)

    print(f"GRPO samples 写入完成：{output_file}")
    print(f"group 数量：{len(groups)}")
    print(f"sample 数量：{len(samples)}")


if __name__ == "__main__":
    main()
