import argparse
import json
import math
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

INPUT_FILE = ROOT_DIR / "data_rl/grpo_samples.jsonl"
OUTPUT_FILE = ROOT_DIR / "data_rl/grpo_samples_with_ref.jsonl"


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


def resolve_optional_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    return resolve_path(path)


def has_valid_ref_logprobs(sample: dict) -> bool:
    ref_logprobs = sample.get("ref_logprobs")
    completion_token_ids = sample.get("completion_token_ids")
    return (
        isinstance(ref_logprobs,list)
        and isinstance(completion_token_ids,list)
        and len(ref_logprobs) == len(completion_token_ids)
        and all(
            isinstance(value,(int,float)) and math.isfinite(float(value))
            for value in ref_logprobs
        )
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="用参考模型为 grpo_samples.jsonl 补 ref_logprobs。"
    )
    parser.add_argument("--input",type=Path,default=INPUT_FILE)
    parser.add_argument("--output",type=Path,default=OUTPUT_FILE)
    parser.add_argument(
        "--model",
        default=None,
        help="参考模型名称，默认使用 policy.model_manager.MODEL_NAME。",
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="参考策略 LoRA adapter 路径，例如 adapters/lora_v3；默认不加载 adapter。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="计算 ref_logprobs 时使用的温度。通常保持 1.0。",
    )
    parser.add_argument("--limit",type=int,default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="即使样本已有 ref_logprobs 也重新计算。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_file = resolve_path(args.input)
    output_file = resolve_path(args.output)

    samples = read_jsonl(input_file)
    if args.limit is not None:
        samples = samples[:args.limit]

    from mlx_lm import load
    from policy.generate_with_logprobs import score_completion_logprobs
    from policy.model_manager import MODEL_NAME
    from trainer.data_formatter import clean_float_list, sanitize_grpo_sample

    model_name = args.model or MODEL_NAME
    adapter_path = resolve_optional_path(args.adapter_path)
    if adapter_path is None:
        print(f"加载 ref model: {model_name}")
        ref_model, tokenizer = load(model_name)
    else:
        print(f"加载 ref model: {model_name}")
        print(f"加载 ref adapter: {adapter_path}")
        ref_model, tokenizer = load(model_name,adapter_path=str(adapter_path))

    enriched = []
    for idx,sample in enumerate(samples,start=1):
        if has_valid_ref_logprobs(sample) and not args.force:
            enriched.append(sanitize_grpo_sample(sample))
            print(f"[{idx}/{len(samples)}] skip {sample['sample_id']}")
            continue

        scored = score_completion_logprobs(
            model=ref_model,
            tokenizer=tokenizer,
            prompt_text=sample["prompt_text"],
            completion_token_ids=sample["completion_token_ids"],
            temperature=args.temperature,
        )
        row = dict(sample)
        row["ref_model_name"] = model_name
        row["ref_adapter_path"] = str(adapter_path) if adapter_path is not None else None
        row["ref_logprobs"] = clean_float_list(
            scored["old_token_logprobs"],
            length=len(sample["completion_token_ids"]),
        )
        enriched.append(sanitize_grpo_sample(row))
        print(f"[{idx}/{len(samples)}] ref_logprobs done {sample['sample_id']}")

    write_jsonl(output_file,enriched)

    print(f"ref_logprobs 写入完成：{output_file}")
    print(f"sample 数量：{len(enriched)}")


if __name__ == "__main__":
    main()
