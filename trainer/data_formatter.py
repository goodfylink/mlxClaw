import math
import json
from typing import Any


DEFAULT_MIN_JUDGE_CONFIDENCE = 0.5


def clean_float(value: Any,default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError,ValueError,OverflowError):
        return default

    return number if math.isfinite(number) else default


def clean_float_list(values: Any,length: int | None = None,default: float = 0.0) -> list[float]:
    if not isinstance(values,list):
        values = []

    cleaned = [clean_float(value,default=default) for value in values]
    if length is None:
        return cleaned

    if len(cleaned) >= length:
        return cleaned[:length]

    return cleaned + [default] * (length - len(cleaned))


def clean_int(value: Any,default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError,ValueError,OverflowError):
        return default


def clean_int_list(values: Any,length: int | None = None,default: int = 0) -> list[int]:
    if not isinstance(values,list):
        values = []

    cleaned = [clean_int(value,default=default) for value in values]

    if length is None:
        return cleaned

    if len(cleaned) >= length:
        return cleaned[:length]

    return cleaned + [default] * (length - len(cleaned))


def response_loss_mask(
        completion_len: int,
        has_next_state: bool,
        reward: float,
        confidence: float | None = None,
        min_confidence: float = DEFAULT_MIN_JUDGE_CONFIDENCE,
) -> list[float]:
    excluded,_ = sample_exclusion(
        has_next_state=has_next_state,
        reward=reward,
        confidence=confidence,
        min_confidence=min_confidence,
    )
    value = 0.0 if excluded else 1.0
    return [value] * completion_len


def sample_exclusion(
        has_next_state: bool,
        reward: float,
        confidence: float | None = None,
        min_confidence: float = DEFAULT_MIN_JUDGE_CONFIDENCE,
        explicit_exclude: bool = False,
) -> tuple[bool,str | None]:
    if explicit_exclude:
        return True,"explicit_exclude"
    if not has_next_state:
        return True,"missing_next_state"
    if clean_float(reward) == 0.0:
        return True,"zero_reward"

    if confidence is not None:
        confidence_value = clean_float(confidence)
        if confidence_value < clean_float(min_confidence):
            return True,"low_confidence"

    return False,None


def json_list_or_empty(value: Any) -> list:
    if isinstance(value,list):
        return value
    if value in (None,""):
        return []
    try:
        parsed = json.loads(value)
    except (TypeError,ValueError,json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed,list) else []


def token_training_vectors(
        prompt_len: int,
        completion_len: int,
        response_mask: list[float],
        advantage: float,
) -> tuple[list[float],list[float]]:
    prompt_label_len = max(prompt_len - 1,0)
    response_mask = clean_float_list(response_mask,length=completion_len)
    advantage_value = clean_float(advantage)

    loss_mask = [0.0] * prompt_label_len + response_mask
    token_advantages = [0.0] * prompt_label_len + [advantage_value] * completion_len
    return loss_mask,token_advantages


def label_len(prompt_len: int,completion_len: int) -> int:
    return max(prompt_len + completion_len - 1,0)


def sanitize_grpo_sample(row: dict) -> dict:
    sample = dict(row)
    prompt_token_ids = clean_int_list(sample.get("prompt_token_ids"))
    completion_token_ids = clean_int_list(sample.get("completion_token_ids"))
    completion_len = len(completion_token_ids)
    token_label_len = label_len(len(prompt_token_ids),completion_len)

    sample["prompt_token_ids"] = prompt_token_ids
    sample["completion_token_ids"] = completion_token_ids
    sample["old_token_logprobs"] = clean_float_list(
        sample.get("old_token_logprobs"),
        length=completion_len,
    )
    if "ref_logprobs" in sample:
        sample["ref_logprobs"] = clean_float_list(
            sample.get("ref_logprobs"),
            length=completion_len,
        )
    if "reward" in sample:
        sample["reward"] = clean_float(sample.get("reward"))
    if "advantage" in sample:
        sample["advantage"] = clean_float(sample.get("advantage"))
    if "response_loss_mask" in sample:
        sample["response_loss_mask"] = clean_float_list(
            sample.get("response_loss_mask"),
            length=completion_len,
        )
    if "loss_mask" in sample:
        sample["loss_mask"] = clean_float_list(
            sample.get("loss_mask"),
            length=token_label_len,
        )
    if "token_advantages" in sample:
        sample["token_advantages"] = clean_float_list(
            sample.get("token_advantages"),
            length=token_label_len,
        )
    return sample
