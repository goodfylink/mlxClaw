import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_FILE = ROOT_DIR / "data_rl/grpo_samples_with_ref.jsonl"


@dataclass(frozen=True)
class SchedulerDecision:
    should_train: bool
    sample_count: int
    min_samples: int
    reasons: list[str]
    blockers: list[str]
    idle_minutes: float | None


@dataclass(frozen=True)
class SchedulerConfig:
    sample_file: Path = DEFAULT_SAMPLE_FILE
    min_samples: int = 16
    sleep_start: str = "23:00"
    sleep_end: str = "07:00"
    idle_threshold_minutes: int = 30
    calendar_command: str | None = None
    calendar_env_var: str = "AGENT_IN_MEETING"


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def count_active_generation_jsonl(path: Path) -> int:
    path = resolve_path(path)
    if not path.exists():
        return 0

    rows = []
    with path.open("r",encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    if not rows:
        return 0

    generations = []
    for row in rows:
        try:
            generation = int(row.get("skill_generation",0) or 0)
        except (AttributeError,TypeError,ValueError,OverflowError):
            generation = 0
        generations.append(generation)

    active_generation = max(generations)
    return sum(1 for generation in generations if generation == active_generation)


def parse_hhmm(value: str) -> time:
    hour,minute = value.split(":",1)
    return time(hour=int(hour),minute=int(minute))


def in_time_window(now: datetime,sleep_start: str,sleep_end: str) -> bool:
    current = now.time()
    start = parse_hhmm(sleep_start)
    end = parse_hhmm(sleep_end)

    if start <= end:
        return start <= current < end

    return current >= start or current < end


def macos_idle_minutes() -> float | None:
    try:
        result = subprocess.run(
            ["ioreg","-c","IOHIDSystem"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return None

    match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)',result.stdout)
    if not match:
        return None

    idle_ns = int(match.group(1))
    return idle_ns / 1_000_000_000 / 60


def calendar_says_in_meeting(config: SchedulerConfig) -> bool:
    env_value = os.getenv(config.calendar_env_var,"").strip().lower()
    if env_value in {"1","true","yes","y","on"}:
        return True

    if not config.calendar_command:
        return False

    try:
        result = subprocess.run(
            config.calendar_command,
            shell=True,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return False

    output = (result.stdout + result.stderr).strip().lower()
    return result.returncode == 0 and output in {"1","true","yes","y","on","meeting"}


def decide(config: SchedulerConfig,now: datetime | None = None) -> SchedulerDecision:
    now = now or datetime.now()
    sample_count = count_active_generation_jsonl(config.sample_file)
    reasons = []
    blockers = []

    if sample_count < config.min_samples:
        blockers.append(
            f"batch_not_full: samples={sample_count}, min_samples={config.min_samples}"
        )

    if in_time_window(now,config.sleep_start,config.sleep_end):
        reasons.append(f"sleep_window:{config.sleep_start}-{config.sleep_end}")

    idle_minutes = macos_idle_minutes()
    if idle_minutes is not None and idle_minutes >= config.idle_threshold_minutes:
        reasons.append(
            f"idle:{idle_minutes:.1f}m>={config.idle_threshold_minutes}m"
        )

    if calendar_says_in_meeting(config):
        reasons.append("calendar_meeting")

    if not reasons:
        blockers.append("no_training_window")

    return SchedulerDecision(
        should_train=not blockers,
        sample_count=sample_count,
        min_samples=config.min_samples,
        reasons=reasons,
        blockers=blockers,
        idle_minutes=idle_minutes,
    )


def decision_to_json(decision: SchedulerDecision) -> str:
    return json.dumps(
        {
            "should_train": decision.should_train,
            "sample_count": decision.sample_count,
            "min_samples": decision.min_samples,
            "reasons": decision.reasons,
            "blockers": decision.blockers,
            "idle_minutes": decision.idle_minutes,
        },
        ensure_ascii=False,
        indent=2,
    )
