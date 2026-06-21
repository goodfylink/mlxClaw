import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from trainer import data_formatter as formatter
from runtime_config import load_config

DEFAULT_INPUT_FILE = ROOT_DIR / "data_rl/grpo_samples_with_ref.jsonl"

REQUIRED_FIELDS = [
    "sample_id",
    "group_id",
    "candidate_id",
    "prompt_token_ids",
    "completion_token_ids",
    "old_token_logprobs",
    "ref_logprobs",
    "reward",
    "advantage",
]


@dataclass(frozen=True)
class GRPOSample:
    sample_id: str
    group_id: str
    candidate_id: str
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    old_token_logprobs: list[float]
    ref_logprobs: list[float]
    reward: float
    advantage: float
    loss_mask: list[float] | None = None
    token_advantages: list[float] | None = None
    response_loss_mask: list[float] | None = None
    question: str | None = None
    response: str | None = None
    visible_to_user: bool | None = None
    reward_source: str | None = None

    @property
    def input_ids(self) -> list[int]:
        return self.prompt_token_ids + self.completion_token_ids

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def completion_len(self) -> int:
        return len(self.completion_token_ids)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        raise FileNotFoundError(f"文件不存在：{path}")

    with path.open("r",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    return rows


def clean_float(value,default: float = 0.0) -> float:
    return formatter.clean_float(value,default=default)


def clean_float_list(values,length: int | None = None,default: float = 0.0) -> list[float]:
    return formatter.clean_float_list(values,length=length,default=default)


def validate_row(row: dict):
    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise ValueError(f"{row.get('sample_id','<unknown>')} 缺少字段: {missing}")

    prompt_token_ids = row["prompt_token_ids"]
    completion_token_ids = row["completion_token_ids"]
    old_token_logprobs = row["old_token_logprobs"]
    ref_logprobs = row["ref_logprobs"]

    if not isinstance(prompt_token_ids,list) or not prompt_token_ids:
        raise ValueError(f"{row['sample_id']} 的 prompt_token_ids 为空或类型错误")

    if not isinstance(completion_token_ids,list) or not completion_token_ids:
        raise ValueError(f"{row['sample_id']} 的 completion_token_ids 为空或类型错误")

    if not all(isinstance(token,int) for token in prompt_token_ids + completion_token_ids):
        raise ValueError(f"{row['sample_id']} 的 token ids 含非整数")

    for field,values in [
        ("old_token_logprobs",old_token_logprobs),
        ("ref_logprobs",ref_logprobs),
    ]:
        if not isinstance(values,list) or len(values) != len(completion_token_ids):
            raise ValueError(
                f"{row['sample_id']} 的 {field} 长度必须等于 completion_token_ids"
            )
        clean_float_list(values,length=len(completion_token_ids))

    for field in ["reward","advantage"]:
        clean_float(row[field])

    label_len = len(prompt_token_ids + completion_token_ids) - 1
    for field in ["loss_mask","token_advantages"]:
        if field in row and row[field] is not None:
            if not isinstance(row[field],list) or len(row[field]) != label_len:
                raise ValueError(
                    f"{row['sample_id']} 的 {field} 长度必须等于 tokens-1"
                )


def row_to_sample(row: dict) -> GRPOSample:
    row = formatter.sanitize_grpo_sample(row)
    validate_row(row)
    return GRPOSample(
        sample_id=row["sample_id"],
        group_id=row["group_id"],
        candidate_id=row["candidate_id"],
        prompt_token_ids=list(row["prompt_token_ids"]),
        completion_token_ids=list(row["completion_token_ids"]),
        old_token_logprobs=clean_float_list(
            row["old_token_logprobs"],
            length=len(row["completion_token_ids"]),
        ),
        ref_logprobs=clean_float_list(
            row["ref_logprobs"],
            length=len(row["completion_token_ids"]),
        ),
        reward=clean_float(row["reward"]),
        advantage=clean_float(row["advantage"]),
        loss_mask=clean_float_list(row.get("loss_mask"),length=(
            len(row["prompt_token_ids"]) + len(row["completion_token_ids"]) - 1
        )) if row.get("loss_mask") is not None else None,
        token_advantages=clean_float_list(row.get("token_advantages"),length=(
            len(row["prompt_token_ids"]) + len(row["completion_token_ids"]) - 1
        )) if row.get("token_advantages") is not None else None,
        response_loss_mask=clean_float_list(
            row.get("response_loss_mask"),
            length=len(row["completion_token_ids"]),
        ) if row.get("response_loss_mask") is not None else None,
        question=row.get("question"),
        response=row.get("response"),
        visible_to_user=row.get("visible_to_user"),
        reward_source=row.get("reward_source"),
    )


class GRPODataset:
    def __init__(self,path: Path = DEFAULT_INPUT_FILE):
        self.path = resolve_path(path)
        rows = read_jsonl(self.path)
        config = load_config()
        if bool(config.get("skills",{}).get("filter_stale_generations",True)):
            rows = filter_latest_skill_generation(rows)
        self.samples = [row_to_sample(row) for row in rows]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self,index: int) -> GRPOSample:
        return self.samples[index]

    def batches(
            self,
            batch_size: int,
            shuffle: bool = False,
            drop_last: bool = False,
            seed: int | None = None,
            pad_token_id: int = 0,
    ) -> Iterator[dict]:
        indices = list(range(len(self.samples)))
        if shuffle:
            rng = random.Random(seed)
            rng.shuffle(indices)

        for start in range(0,len(indices),batch_size):
            batch_indices = indices[start:start + batch_size]
            if drop_last and len(batch_indices) < batch_size:
                continue

            yield collate_grpo_samples(
                [self.samples[index] for index in batch_indices],
                pad_token_id=pad_token_id,
            )


def _pad(values: list, length: int, pad_value):
    return values + [pad_value] * (length - len(values))


def collate_grpo_samples(samples: list[GRPOSample],pad_token_id: int = 0) -> dict:
    if not samples:
        raise ValueError("samples 不能为空")

    max_seq_len = max(len(sample.input_ids) for sample in samples)
    max_label_len = max_seq_len - 1

    input_ids = []
    labels = []
    action_mask = []
    loss_mask = []
    old_token_logprobs = []
    ref_logprobs = []
    token_advantages = []

    for sample in samples:
        tokens = sample.input_ids
        label_values = tokens[1:]

        prompt_label_len = sample.prompt_len - 1
        sample_action_mask = [0] * prompt_label_len + [1] * sample.completion_len
        sample_loss_mask = (
            sample.loss_mask
            if sample.loss_mask is not None
            else [0.0] * prompt_label_len + (
                sample.response_loss_mask
                if sample.response_loss_mask is not None
                else [1.0] * sample.completion_len
            )
        )
        sample_token_advantages = (
            sample.token_advantages
            if sample.token_advantages is not None
            else [0.0] * prompt_label_len + [sample.advantage] * sample.completion_len
        )
        sample_old_logprobs = [0.0] * prompt_label_len + sample.old_token_logprobs
        sample_ref_logprobs = [0.0] * prompt_label_len + sample.ref_logprobs

        if len(label_values) != len(sample_action_mask):
            raise ValueError(f"{sample.sample_id} 的 labels/action_mask 长度不一致")
        if len(label_values) != len(sample_loss_mask):
            raise ValueError(f"{sample.sample_id} 的 labels/loss_mask 长度不一致")
        if len(label_values) != len(sample_token_advantages):
            raise ValueError(f"{sample.sample_id} 的 labels/token_advantages 长度不一致")

        input_ids.append(_pad(tokens,max_seq_len,pad_token_id))
        labels.append(_pad(label_values,max_label_len,-100))
        action_mask.append(_pad(sample_action_mask,max_label_len,0))
        loss_mask.append(_pad(sample_loss_mask,max_label_len,0.0))
        old_token_logprobs.append(_pad(sample_old_logprobs,max_label_len,0.0))
        ref_logprobs.append(_pad(sample_ref_logprobs,max_label_len,0.0))
        token_advantages.append(_pad(sample_token_advantages,max_label_len,0.0))

    return {
        "sample_ids": [sample.sample_id for sample in samples],
        "group_ids": [sample.group_id for sample in samples],
        "candidate_ids": [sample.candidate_id for sample in samples],
        "input_ids": input_ids,
        "labels": labels,
        "action_mask": action_mask,
        "loss_mask": loss_mask,
        "old_token_logprobs": old_token_logprobs,
        "ref_logprobs": ref_logprobs,
        "advantages": token_advantages,
        "sample_advantages": [sample.advantage for sample in samples],
        "rewards": [sample.reward for sample in samples],
        "prompt_lens": [sample.prompt_len for sample in samples],
        "completion_lens": [sample.completion_len for sample in samples],
    }


def filter_latest_skill_generation(rows: list[dict]) -> list[dict]:
    if not rows:
        return rows
    generations = []
    for row in rows:
        try:
            generations.append(int(row.get("skill_generation",0) or 0))
        except (TypeError,ValueError,OverflowError):
            generations.append(0)
    latest = max(generations)
    return [
        row for row,generation in zip(rows,generations)
        if generation == latest
    ]


def to_mlx_batch(batch: dict) -> dict:
    import mlx.core as mx

    return {
        **batch,
        "input_ids": mx.array(batch["input_ids"]),
        "labels": mx.array(batch["labels"]),
        "action_mask": mx.array(batch["action_mask"]),
        "loss_mask": mx.array(batch["loss_mask"]),
        "old_token_logprobs": mx.array(batch["old_token_logprobs"]),
        "ref_logprobs": mx.array(batch["ref_logprobs"]),
        "advantages": mx.array(batch["advantages"]),
        "rewards": mx.array(batch["rewards"]),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="加载 GRPO 样本并预览 batch。")
    parser.add_argument("--input",type=Path,default=DEFAULT_INPUT_FILE)
    parser.add_argument("--batch-size",type=int,default=2)
    parser.add_argument("--pad-token-id",type=int,default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = GRPODataset(args.input)
    batch = next(dataset.batches(args.batch_size,pad_token_id=args.pad_token_id))

    print(f"dataset: {dataset.path}")
    print(f"samples: {len(dataset)}")
    print(f"batch_size: {len(batch['sample_ids'])}")
    print(f"input_ids shape: {len(batch['input_ids'])} x {len(batch['input_ids'][0])}")
    print(f"labels shape: {len(batch['labels'])} x {len(batch['labels'][0])}")
    print(f"action tokens: {sum(sum(row) for row in batch['action_mask'])}")
    print(f"first sample: {batch['sample_ids'][0]}")


if __name__ == "__main__":
    main()
