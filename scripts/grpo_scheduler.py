import argparse
import subprocess
import sys
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from trainer.grpo_scheduler import (
    DEFAULT_SAMPLE_FILE,
    SchedulerConfig,
    decide,
    decision_to_json,
)
from runtime_config import load_config, resolve_project_path


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT_DIR / path


def train_command(args) -> list[str]:
    cmd = [
        sys.executable,
        str(ROOT_DIR / "trainer/train_grpo_lora.py"),
        "--input", str(resolve_path(args.sample_file)),
        "--adapter-path", str(resolve_path(args.adapter_path)),
        "--checkpoint-dir", str(resolve_path(args.checkpoint_dir)),
        "--iters", str(args.iters),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--report-every", str(args.report_every),
        "--save-every", str(args.save_every),
    ]

    if args.shuffle:
        cmd.append("--shuffle")

    return cmd


def run_once(args) -> int:
    config = SchedulerConfig(
        sample_file=resolve_path(args.sample_file),
        min_samples=args.min_samples,
        sleep_start=args.sleep_start,
        sleep_end=args.sleep_end,
        idle_threshold_minutes=args.idle_threshold_minutes,
        calendar_command=args.calendar_command,
        calendar_env_var=args.calendar_env_var,
    )
    decision = decide(config)
    print(decision_to_json(decision),flush=True)

    if not decision.should_train:
        return 0

    cmd = train_command(args)
    print("training command:", " ".join(cmd),flush=True)
    if args.dry_run:
        return 0

    result = subprocess.run(cmd,check=False,cwd=ROOT_DIR)
    return result.returncode


def watch(args) -> int:
    while True:
        code = run_once(args)
        if code != 0:
            return code
        time.sleep(args.poll_seconds)


def parse_args():
    config = load_config()
    scheduler_config = config["scheduler"]
    training_config = config["training"]
    parser = argparse.ArgumentParser(
        description="GRPO 离线训练 scheduler：batch 满后等待睡眠/空闲/会议窗口再训练。"
    )
    parser.add_argument(
        "--sample-file",
        type=Path,
        default=resolve_project_path(scheduler_config.get("sample_file",DEFAULT_SAMPLE_FILE)),
    )
    parser.add_argument("--min-samples",type=int,default=int(scheduler_config.get("min_samples",16)))
    parser.add_argument("--sleep-start",default=scheduler_config.get("sleep_start","23:00"))
    parser.add_argument("--sleep-end",default=scheduler_config.get("sleep_end","07:00"))
    parser.add_argument(
        "--idle-threshold-minutes",
        type=int,
        default=int(scheduler_config.get("idle_threshold_minutes",30)),
    )
    parser.add_argument("--calendar-command",default=scheduler_config.get("calendar_command"))
    parser.add_argument("--calendar-env-var",default=scheduler_config.get("calendar_env_var","AGENT_IN_MEETING"))

    parser.add_argument("--adapter-path",type=Path,default=resolve_project_path(training_config.get("adapter_path","adapters/openclaw_lora")))
    parser.add_argument("--checkpoint-dir",type=Path,default=resolve_project_path(training_config.get("checkpoint_dir","adapters/openclaw_lora_checkpoints")))
    parser.add_argument("--iters",type=int,default=int(training_config.get("iters",10)))
    parser.add_argument("--batch-size",type=int,default=int(training_config.get("batch_size",1)))
    parser.add_argument("--learning-rate",type=float,default=float(training_config.get("learning_rate",1e-6)))
    parser.add_argument("--report-every",type=int,default=int(training_config.get("report_every",1)))
    parser.add_argument("--save-every",type=int,default=int(training_config.get("save_every",10)))
    parser.add_argument("--shuffle",action="store_true",default=bool(training_config.get("shuffle",False)))

    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--watch",action="store_true")
    parser.add_argument("--poll-seconds",type=int,default=int(scheduler_config.get("poll_seconds",300)))
    return parser.parse_args()


def main():
    args = parse_args()
    raise SystemExit(watch(args) if args.watch else run_once(args))


if __name__ == "__main__":
    main()
