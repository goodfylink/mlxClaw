import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from trainer.grpo_dataset import DEFAULT_INPUT_FILE, GRPODataset
from trainer.data_quality import latest_skill_generation, quality_stats, read_jsonl


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="加载并校验真正 GRPO LoRA 训练需要的样本文件。"
    )
    parser.add_argument("--input",type=Path,default=DEFAULT_INPUT_FILE)
    parser.add_argument("--batch-size",type=int,default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    input_file = resolve_path(args.input)
    dataset = GRPODataset(input_file)
    batch = next(dataset.batches(args.batch_size))
    rows = read_jsonl(input_file)
    stats = quality_stats(
        rows,
        current_skill_generation=latest_skill_generation(rows),
    )

    print(f"GRPO 训练样本校验通过：{input_file}")
    print(f"sample 数量：{len(dataset)}")
    print(
        "quality: "
        f"effective={stats['effective_samples']} "
        f"positive={stats['positive_samples']} "
        f"negative={stats['negative_samples']} "
        f"active_tokens={stats['active_tokens']} "
        f"excluded={stats['excluded_samples']} "
        f"stale_generation={stats['stale_generation_samples']} "
        f"skill_generation={stats['current_skill_generation']}"
    )
    print(
        "batch shape: "
        f"{len(batch['input_ids'])} x {len(batch['input_ids'][0])} input_ids, "
        f"{len(batch['labels'])} x {len(batch['labels'][0])} labels"
    )
    print("下一步训练入口应只消费这些已包含 advantage/ref_logprobs 的样本。")


if __name__ == "__main__":
    main()
