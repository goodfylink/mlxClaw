import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from judge.direct_response_judge import (
    DIRECT_JUDGE_SYSTEM_PROMPT,
    build_direct_judge_prompt,
    parse_direct_judge_output,
)
from judge.external_judge_client import ExternalJudgeClient
from policy.model_manager import MODEL_NAME


DEFAULT_EVAL_FILE = ROOT_DIR / "data/eval.jsonl"
DEFAULT_OUTPUT_FILE = ROOT_DIR / "data_rl/eval_adapter_results.jsonl"
DEFAULT_SUMMARY_FILE = ROOT_DIR / "data_rl/eval_adapter_summary.json"

SYSTEM_PROMPT = "你是一个严谨的 AI 微调老师，回答要准确、简洁，不要重复。"


def resolve_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    return path if path.is_absolute() else ROOT_DIR / path


def parse_adapter_spec(spec: str) -> tuple[str,str | None]:
    if "=" in spec:
        name,path = spec.split("=",1)
        path = path.strip()
        return name.strip(), path or None

    if spec == "base":
        return "base", None

    path = resolve_path(Path(spec))
    return path.name, str(path)


def load_eval_questions(path: Path) -> list[str]:
    questions = []
    with path.open("r",encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            messages = item.get("messages") or []
            if not messages:
                continue
            questions.append(messages[0]["content"])

    return questions


def build_prompt(tokenizer,question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def judge_answer(judge_client,question: str,answer: str) -> dict:
    raw = judge_client.chat(
        system_prompt=DIRECT_JUDGE_SYSTEM_PROMPT,
        user_prompt=build_direct_judge_prompt(question,answer),
    )
    return parse_direct_judge_output(raw)


def write_jsonl(path: Path,rows: list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False) + "\n")


def summarize(rows: list[dict]) -> dict:
    by_adapter = defaultdict(list)
    for row in rows:
        by_adapter[row["adapter_name"]].append(row)

    summary = {}
    for name,items in by_adapter.items():
        rewards = [item["reward"] for item in items]
        confidences = [item["confidence"] for item in items]
        summary[name] = {
            "count": len(items),
            "reward_sum": sum(rewards),
            "reward_avg": sum(rewards) / len(rewards) if rewards else 0,
            "confidence_avg": (
                sum(confidences) / len(confidences) if confidences else 0
            ),
            "reward_distribution": {
                "-1": sum(1 for reward in rewards if reward == -1),
                "0": sum(1 for reward in rewards if reward == 0),
                "1": sum(1 for reward in rewards if reward == 1),
            },
        }

    best = sorted(
        summary.items(),
        key=lambda item: (
            item[1]["reward_avg"],
            item[1]["reward_sum"],
            item[1]["confidence_avg"],
        ),
        reverse=True,
    )

    return {
        "summary": summary,
        "ranking": [name for name,_ in best],
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="自动对比 base / SFT LoRA / GRPO LoRA 的回答质量。"
    )
    parser.add_argument("--eval-file",type=Path,default=DEFAULT_EVAL_FILE)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--summary",type=Path,default=DEFAULT_SUMMARY_FILE)
    parser.add_argument("--model",default=MODEL_NAME)
    parser.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="格式 name=path。可重复传入。特殊值 base 表示基础模型。",
    )
    parser.add_argument("--max-tokens",type=int,default=200)
    parser.add_argument("--limit",type=int,default=None)
    parser.add_argument("--skip-judge",action="store_true")
    return parser.parse_args()


def default_adapters() -> list[tuple[str,str | None]]:
    return [
        ("base",None),
        ("lora_v3",str(ROOT_DIR / "adapters/lora_v3")),
        ("grpo_lora_v1",str(ROOT_DIR / "adapters/grpo_lora_v1")),
    ]


def main():
    args = parse_args()
    eval_file = resolve_path(args.eval_file)
    output_file = resolve_path(args.output)
    summary_file = resolve_path(args.summary)

    adapters = [parse_adapter_spec(spec) for spec in args.adapter]
    if not adapters:
        adapters = default_adapters()

    questions = load_eval_questions(eval_file)
    if args.limit is not None:
        questions = questions[:args.limit]

    from mlx_lm import generate, load

    judge_client = None if args.skip_judge else ExternalJudgeClient()
    rows = []

    for adapter_name,adapter_path in adapters:
        if adapter_path is not None and not Path(adapter_path).exists():
            print(f"跳过 {adapter_name}: adapter 不存在 {adapter_path}",flush=True)
            continue

        print(f"\n=== Evaluating {adapter_name} ===",flush=True)
        if adapter_path is None:
            model,tokenizer = load(args.model)
        else:
            model,tokenizer = load(args.model,adapter_path=adapter_path)

        for idx,question in enumerate(questions,start=1):
            prompt = build_prompt(tokenizer,question)
            answer = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=args.max_tokens,
                verbose=False,
            )

            if judge_client is None:
                judged = {"reward": 0, "confidence": 0.0, "reason": ""}
            else:
                judged = judge_answer(judge_client,question,answer)

            row = {
                "adapter_name": adapter_name,
                "adapter_path": adapter_path,
                "question_index": idx,
                "question": question,
                "answer": answer,
                "reward": judged["reward"],
                "confidence": judged["confidence"],
                "judge_reason": judged["reason"],
            }
            rows.append(row)
            print(
                f"[{adapter_name}] Q{idx} reward={row['reward']} "
                f"answer={answer[:80]}",
                flush=True,
            )

    write_jsonl(output_file,rows)
    report = summarize(rows)
    summary_file.parent.mkdir(parents=True,exist_ok=True)
    summary_file.write_text(
        json.dumps(report,ensure_ascii=False,indent=2),
        encoding="utf-8",
    )

    print(f"\nresults: {output_file}")
    print(f"summary: {summary_file}")
    print("ranking:", " > ".join(report["ranking"]))


if __name__ == "__main__":
    main()
