import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trainer.data_formatter import clean_float, clean_float_list


@dataclass(frozen=True)
class QualityThresholds:
    min_effective_samples: int = 2
    min_positive_samples: int = 1
    min_negative_samples: int = 1
    min_active_tokens: int = 1


def read_jsonl(path: Path) -> list[dict[str,Any]]:
    rows = []
    with path.open("r",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sample_active_tokens(row: dict[str,Any]) -> int:
    loss_mask = row.get("loss_mask")
    if not isinstance(loss_mask,list):
        response_loss_mask = row.get("response_loss_mask")
        loss_mask = response_loss_mask if isinstance(response_loss_mask,list) else []

    return sum(1 for value in clean_float_list(loss_mask) if value > 0.0)


def sample_is_effective(row: dict[str,Any]) -> bool:
    return (
        not bool(row.get("exclude",False))
        and clean_float(row.get("reward")) != 0.0
        and sample_active_tokens(row) > 0
    )


def latest_skill_generation(rows: list[dict[str,Any]]) -> int:
    generations = []
    for row in rows:
        try:
            generations.append(int(row.get("skill_generation",0) or 0))
        except (TypeError,ValueError,OverflowError):
            generations.append(0)
    return max(generations) if generations else 0


def quality_stats(
        rows: list[dict[str,Any]],
        current_skill_generation: int | None = None,
) -> dict[str,Any]:
    stale_generation_count = 0
    if current_skill_generation is not None:
        filtered_rows = []
        for row in rows:
            row_generation = int(row.get("skill_generation",0) or 0)
            if row_generation == current_skill_generation:
                filtered_rows.append(row)
            else:
                stale_generation_count += 1
        rows = filtered_rows

    effective = [row for row in rows if sample_is_effective(row)]
    positive = [row for row in effective if clean_float(row.get("reward")) > 0.0]
    negative = [row for row in effective if clean_float(row.get("reward")) < 0.0]
    active_tokens = sum(sample_active_tokens(row) for row in effective)

    exclude_reasons: dict[str,int] = {}
    for row in rows:
        reason = row.get("exclude_reason")
        if bool(row.get("exclude",False)):
            reason = reason or "excluded"
        if reason:
            exclude_reasons[str(reason)] = exclude_reasons.get(str(reason),0) + 1

    return {
        "total_samples": len(rows),
        "effective_samples": len(effective),
        "positive_samples": len(positive),
        "negative_samples": len(negative),
        "active_tokens": active_tokens,
        "excluded_samples": len(rows) - len(effective),
        "stale_generation_samples": stale_generation_count,
        "current_skill_generation": current_skill_generation,
        "exclude_reasons": exclude_reasons,
    }


def validate_quality(
        rows: list[dict[str,Any]],
        thresholds: QualityThresholds,
        current_skill_generation: int | None = None,
) -> tuple[bool,list[str],dict[str,Any]]:
    stats = quality_stats(rows,current_skill_generation=current_skill_generation)
    failures = []

    checks = [
        ("effective_samples","min_effective_samples"),
        ("positive_samples","min_positive_samples"),
        ("negative_samples","min_negative_samples"),
        ("active_tokens","min_active_tokens"),
    ]
    for stat_key,threshold_key in checks:
        actual = int(stats[stat_key])
        required = int(getattr(thresholds,threshold_key))
        if actual < required:
            failures.append(f"{stat_key}={actual} < {threshold_key}={required}")

    return not failures,failures,stats


def load_thresholds(config: dict[str,Any]) -> tuple[bool,QualityThresholds]:
    guard = config.get("training",{}).get("quality_guard",{})
    if not isinstance(guard,dict):
        guard = {}

    enabled = bool(guard.get("enabled",True))
    return enabled,QualityThresholds(
        min_effective_samples=int(guard.get("min_effective_samples",2)),
        min_positive_samples=int(guard.get("min_positive_samples",1)),
        min_negative_samples=int(guard.get("min_negative_samples",1)),
        min_active_tokens=int(guard.get("min_active_tokens",1)),
    )
