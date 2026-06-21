import json
import argparse
import math
import sys
import uuid
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from judge.external_judge_client import ExternalJudgeClient
from judge.direct_response_judge import (
    DIRECT_JUDGE_SYSTEM_PROMPT,
    build_direct_judge_prompt,
    parse_direct_judge_output,
)
from runtime_config import load_config
from trainer.data_formatter import (
    clean_float,
    clean_float_list,
    response_loss_mask,
    sample_exclusion,
    sanitize_grpo_sample,
)

INPUT_FILE = ROOT_DIR / "data_rl/conversation_samples.jsonl"
OUTPUT_FILE = ROOT_DIR / "data_rl/grpo_groups.jsonl"

HIDDEN_CANDIDATES = 3
MAX_NEW_TOKENS = 200
HIDDEN_TEMPERATURE = 0.8
VISIBLE_TEMPERATURE = 0.3

def real_jsonl(path: Path) -> list[dict]:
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
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def is_valid_logprob_list(values,expected_len: int) -> bool:
    if not isinstance(values,list) or len(values) != expected_len:
        return False

    for value in values:
        if not isinstance(value,(int,float)):
            return False
        number = float(value)
        if not math.isfinite(number) or number > 0:
            return False
    return True


def build_visible_candidate(
        sample: dict,
        model,
        tokenizer,
        judge_client,
        judge_votes: int,
        visible_temperature: float,
        min_confidence: float,
) -> dict:
    sample = sanitize_grpo_sample(sample)
    completion_token_ids = sample["completion_token_ids"]
    old_token_logprobs = sample.get("old_token_logprobs")
    recomputed_logprobs = False

    if not is_valid_logprob_list(old_token_logprobs,len(completion_token_ids)):
        from policy.generate_with_logprobs import score_completion_logprobs

        scored = score_completion_logprobs(
            model=model,
            tokenizer=tokenizer,
            prompt_text=sample["prompt_text"],
            completion_token_ids=completion_token_ids,
            temperature=visible_temperature,
        )
        old_token_logprobs = scored["old_token_logprobs"]
        recomputed_logprobs = True

    next_state_reward = clean_float(sample["reward"])
    has_next_state = bool(sample.get("has_next_state",sample.get("next_user_message")))
    next_state_confidence = clean_float(sample.get("judge_confidence"))
    direct_judged = judge_direct(
        judge_client=judge_client,
        question=sample["user_message"],
        answer=sample["assistant_response"],
        votes=judge_votes,
    )
    reward = clean_float(direct_judged["reward"])
    confidence = clean_float(direct_judged["confidence"])
    exclude,exclude_reason = sample_exclusion(
        has_next_state=has_next_state,
        reward=reward,
        confidence=confidence,
        min_confidence=min_confidence,
    )
    sample_response_loss_mask = response_loss_mask(
        completion_len=len(completion_token_ids),
        has_next_state=has_next_state,
        reward=reward,
        confidence=confidence,
        min_confidence=min_confidence,
    )
    if exclude:
        sample_response_loss_mask = [0.0] * len(completion_token_ids)
    row = {
        "candidate_id": f"c_{uuid.uuid4().hex}",
        "visible_to_user": True,
        "reward_source": "prm_direct",

        "turn_id": sample.get("turn_id"),
        "conversation_id": sample.get("conversation_id"),
        "turn_index": sample.get("turn_index"),

        "question": sample["user_message"],
        "prompt_text": sample["prompt_text"],
        "response": sample["assistant_response"],

        "prompt_token_ids": sample["prompt_token_ids"],
        "completion_token_ids": completion_token_ids,
        "old_token_logprobs": clean_float_list(
            old_token_logprobs,
            length=len(completion_token_ids),
        ),
        "response_loss_mask": sample_response_loss_mask,
        "has_next_state": has_next_state,
        "exclude": exclude,
        "exclude_reason": exclude_reason,

        "reward": reward,
        "judge_reason": direct_judged["reason"],
        "judge_confidence": confidence,
        "next_state_reward": next_state_reward,
        "next_state_judge_reason": sample.get("judge_reason"),
        "next_state_judge_confidence": next_state_confidence,

        "adapter_version": sample["adapter_version"],
        "recomputed_old_token_logprobs": recomputed_logprobs,
        "search_used": bool(sample.get("search_used",False)),
        "search_query": sample.get("search_query"),
        "search_context": sample.get("search_context"),
        "search_results": sample.get("search_results") or [],
        "search_error": sample.get("search_error"),
        "search_decision_reason": sample.get("search_decision_reason"),
        "skill_generation": int(sample.get("skill_generation") or 0),
        "active_skill_names": sample.get("active_skill_names") or [],
    }
    return sanitize_grpo_sample(row)


def judge_direct(judge_client,question: str,answer: str,votes: int = 3) -> dict:
    user_prompt = build_direct_judge_prompt(
        question=question,
        answer=answer
    )

    vote_results = []
    for vote_index in range(1,votes + 1):
        try:
            raw = judge_client.chat(
                system_prompt=DIRECT_JUDGE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.2,
            )
            parsed = parse_direct_judge_output(raw)
        except Exception as exc:
            parsed = {
                "reward": 0,
                "confidence": 0.0,
                "reason": f"vote {vote_index} judge 调用失败：{exc}",
            }

        parsed["vote_index"] = vote_index
        vote_results.append(parsed)

    rewards = [int(vote["reward"]) for vote in vote_results]
    counts = {reward: rewards.count(reward) for reward in [-1,0,1]}
    final_reward = max(counts.items(),key=lambda item: item[1])[0]
    if counts[final_reward] <= len(rewards) / 2:
        avg_reward = sum(rewards) / len(rewards)
        if avg_reward > 0:
            final_reward = 1
        elif avg_reward < 0:
            final_reward = -1
        else:
            final_reward = 0

    agreement = sum(1 for reward in rewards if reward == final_reward) / len(rewards)
    confidence = (
        sum(float(vote.get("confidence",0.0)) for vote in vote_results)
        / len(vote_results)
        * agreement
    )
    reasons = [
        f"vote{vote['vote_index']}={vote['reward']}: {vote['reason']}"
        for vote in vote_results
    ]
    return {
        "reward": final_reward,
        "confidence": round(confidence,4),
        "reason": (
            f"direct judge 多票评分 rewards={rewards}, final={final_reward}. "
            + " | ".join(reasons)
        ),
    }


def build_prompt(tokenizer,user_message: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的 AI 微调老师，回答要准确、简洁，不要重复。"
        },
        {
            "role": "user",
            "content": user_message
        }
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )


def parse_args():
    judge_config = load_config()["judge"]
    parser = argparse.ArgumentParser(
        description="为真实 next_state reward 样本补隐藏候选回答，构造成 GRPO groups。"
    )
    parser.add_argument("--input",type=Path,default=INPUT_FILE)
    parser.add_argument("--output",type=Path,default=OUTPUT_FILE)
    parser.add_argument("--hidden-candidates",type=int,default=HIDDEN_CANDIDATES)
    parser.add_argument("--max-new-tokens",type=int,default=MAX_NEW_TOKENS)
    parser.add_argument("--hidden-temperature",type=float,default=HIDDEN_TEMPERATURE)
    parser.add_argument("--visible-temperature",type=float,default=VISIBLE_TEMPERATURE)
    parser.add_argument("--judge-votes",type=int,default=int(judge_config.get("votes",3)))
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=float(judge_config.get("min_confidence",0.5)),
        help="低于该 judge confidence 的候选 loss_mask=0。",
    )
    parser.add_argument("--limit",type=int,default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    input_file = args.input if args.input.is_absolute() else ROOT_DIR / args.input
    output_file = args.output if args.output.is_absolute() else ROOT_DIR / args.output

    judged_samples = [
        sample for sample in real_jsonl(input_file)
        if bool(sample.get("has_next_state",sample.get("next_user_message")))
    ]
    if args.limit is not None:
        judged_samples = judged_samples[:args.limit]

    from policy.model_manager import ModelManager
    from policy.generate_with_logprobs import (
        generate_with_logprobs,
    )

    model_manager = ModelManager()
    model, tokenizer, adapter_version = model_manager.get()

    judge_client = ExternalJudgeClient()

    groups = []

    for idx, sample in enumerate(judged_samples, start=1):
        question = sample["user_message"]
        group_id = f"g_{uuid.uuid4().hex}"

        print(f"\n[{idx}/{len(judged_samples)}] 构造 group: {question}")

        candidates = []

        # 1. 真实展示给用户的回答：训练 reward 用 direct judge；next_state 反馈保留为元数据。
        visible_candidate = build_visible_candidate(
            sample=sample,
            model=model,
            tokenizer=tokenizer,
            judge_client=judge_client,
            judge_votes=args.judge_votes,
            visible_temperature=args.visible_temperature,
            min_confidence=args.min_confidence,
        )
        candidates.append(visible_candidate)
        if visible_candidate["recomputed_old_token_logprobs"]:
            print("  visible old_token_logprobs 已重新计算")
        print(
            f"  visible reward={visible_candidate['reward']} "
            f"next_state_reward={visible_candidate.get('next_state_reward')}"
        )

        # 2. 隐藏候选回答：reward 来自 PRM direct judge
        prompt_text = build_prompt(tokenizer, question)

        for _ in range(args.hidden_candidates):
            result = generate_with_logprobs(
                model=model,
                tokenizer=tokenizer,
                prompt_text=prompt_text,
                max_new_tokens=args.max_new_tokens,
                temperature=args.hidden_temperature,
            )

            judged = judge_direct(
                judge_client=judge_client,
                question=question,
                answer=result["response"],
                votes=args.judge_votes,
            )

            reward = clean_float(judged["reward"])
            confidence = clean_float(judged["confidence"])
            exclude,exclude_reason = sample_exclusion(
                has_next_state=True,
                reward=reward,
                confidence=confidence,
                min_confidence=args.min_confidence,
            )
            candidates.append(sanitize_grpo_sample({
                "candidate_id": f"c_{uuid.uuid4().hex}",
                "visible_to_user": False,
                "reward_source": "prm_direct",

                "question": question,
                "prompt_text": prompt_text,
                "response": result["response"],

                "prompt_token_ids": result["prompt_token_ids"],
                "completion_token_ids": result["completion_token_ids"],
                "old_token_logprobs": result["old_token_logprobs"],
                "response_loss_mask": response_loss_mask(
                    completion_len=len(result["completion_token_ids"]),
                    has_next_state=True,
                    reward=reward,
                    confidence=confidence,
                    min_confidence=args.min_confidence,
                ),
                "has_next_state": True,
                "exclude": exclude,
                "exclude_reason": exclude_reason,

                "reward": reward,
                "judge_reason": judged["reason"],
                "judge_confidence": confidence,

                "adapter_version": adapter_version,
            }))

            print(
                f"  hidden reward={judged['reward']} "
                f"answer={result['response'][:60]}"
            )

        group = {
            "group_id": group_id,
            "question": question,
            "source_turn_id": sample.get("turn_id"),
            "source_conversation_id": sample.get("conversation_id"),
            "source_turn_index": sample.get("turn_index"),
            "candidates": candidates,
        }

        groups.append(group)

    write_jsonl(output_file, groups)

    print(f"\nGRPO group 构造完成：{output_file}")
    print(f"group 数量：{len(groups)}")


if __name__ == "__main__":
    main()
