import argparse
import json
from pathlib import Path

import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from storage.trajectory_store import TrajectoryStore
from runtime_config import load_config
from trainer.data_formatter import (
    clean_float,
    clean_float_list,
    clean_int_list,
    json_list_or_empty,
    response_loss_mask,
    sample_exclusion,
)


DEFAULT_OUTPUT_FILE = ROOT_DIR / "data_rl/conversation_samples.jsonl"


def resolve_output(path: Path) -> Path:
    if path.is_absolute():
        return path
    return ROOT_DIR / path


def parse_args():
    parser = argparse.ArgumentParser(
        description="导出已完成 PRM 打分的真实对话样本。"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="输出 JSONL 文件，默认 data_rl/conversation_samples.jsonl。",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10000,
        help="最多导出的样本数。",
    )
    parser.add_argument(
        "--allow-empty-overwrite",
        action="store_true",
        help="允许没有 judged 样本时覆盖已有输出为空文件。",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=None,
        help="低于该 judge confidence 的样本 loss_mask=0；默认读取 judge.min_confidence。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_file = resolve_output(args.output)
    config = load_config()
    min_confidence = (
        float(config["judge"].get("min_confidence",0.5))
        if args.min_confidence is None
        else args.min_confidence
    )

    store = TrajectoryStore()
    rows = store.load_training_turns(limit=args.limit,include_pending=True)

    if not rows and output_file.exists() and not args.allow_empty_overwrite:
        print("没有可导出的 judged 样本；保留已有输出文件。")
        print(f"输出文件：{output_file}")
        print("如需覆盖为空文件，请显式传入 --allow-empty-overwrite。")
        return

    output_file.parent.mkdir(parents=True, exist_ok=True)

    count = 0

    with output_file.open("w", encoding="utf-8") as f:
        for row in rows:
            completion_token_ids = clean_int_list(
                json_list_or_empty(row["completion_token_ids"])
            )
            old_token_logprobs = clean_float_list(
                json_list_or_empty(row["old_token_logprobs"]),
                length=len(completion_token_ids),
            )
            reward = clean_float(row["reward"])
            confidence = clean_float(row["judge_confidence"])
            has_next_state = bool(row.get("next_user_message"))
            exclude,exclude_reason = sample_exclusion(
                has_next_state=has_next_state,
                reward=reward,
                confidence=confidence if has_next_state else None,
                min_confidence=min_confidence,
            )
            sample_response_loss_mask = response_loss_mask(
                completion_len=len(completion_token_ids),
                has_next_state=has_next_state,
                reward=reward,
                confidence=confidence if has_next_state else None,
                min_confidence=min_confidence,
            )

            sample = {
                "turn_id": row["id"],
                "conversation_id": row["conversation_id"],
                "turn_index": row["turn_index"],
                "turn_type": row.get("turn_type","main"),
                "status": row.get("status"),

                "user_message": row["user_message"],
                "prompt_text": row["prompt_text"],
                "assistant_response": row["assistant_response"],

                "prompt_token_ids": clean_int_list(
                    json_list_or_empty(row["prompt_token_ids"])
                ),
                "completion_token_ids": completion_token_ids,
                "old_token_logprobs": old_token_logprobs,

                "next_user_message": row["next_user_message"],
                "next_state_label": row["next_state_label"],
                "reward": reward,
                "judge_reason": row["judge_reason"],
                "judge_confidence": confidence,
                "has_next_state": has_next_state,
                "exclude": exclude,
                "exclude_reason": exclude_reason,
                "response_loss_mask": sample_response_loss_mask,

                "adapter_version": row["adapter_version"],
                "model_name": row["model_name"],
                "search_used": bool(row.get("search_used",0)),
                "search_query": row.get("search_query"),
                "search_context": row.get("search_context"),
                "search_results": json_list_or_empty(row.get("search_results")),
                "search_error": row.get("search_error"),
                "search_decision_reason": row.get("search_decision_reason"),
                "skill_generation": int(row.get("skill_generation") or 0),
                "active_skill_names": json_list_or_empty(row.get("active_skill_names")),
            }

            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            count += 1

    print(f"导出完成：{output_file}")
    print(f"样本数量：{count}")


if __name__ == "__main__":
    main()
