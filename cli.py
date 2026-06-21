import argparse
import json
import subprocess
import sys
from pathlib import Path

from runtime_config import load_config


ROOT_DIR = Path(__file__).resolve().parent


COMMANDS = {
    "chat": ["scripts/run_trajectory_chat.py"],
    "auto-chat": ["scripts/run_auto_chat.py"],
    "export": ["scripts/export_judged_samples.py"],
    "build-groups": ["scripts/build_grpo_groups.py"],
    "inspect-groups": ["scripts/inspect_grpo_groups.py"],
    "expand": ["scripts/expand_grpo_samples.py"],
    "ref-logprobs": ["scripts/add_ref_logprobs.py"],
    "prepare": ["trainer/prepare_grpo_batch.py"],
    "train": ["trainer/train_grpo_lora.py"],
    "eval": ["scripts/evaluate_adapters.py"],
    "switch": ["scripts/switch_adapter.py"],
    "scheduler": ["scripts/grpo_scheduler.py"],
}


PIPELINE_STEPS = [
    "export",
    "build-groups",
    "expand",
    "ref-logprobs",
    "prepare",
]


EVAL_SUMMARY_FILE = ROOT_DIR / "data_rl/eval_adapter_summary.json"


def redact_secrets(value):
    if isinstance(value,dict):
        redacted = {}
        for key,item in value.items():
            normalized_key = key.lower()
            secret_keys = {
                "api_key",
                "access_token",
                "auth_token",
                "bearer_token",
                "secret",
            }
            if normalized_key in secret_keys or normalized_key.endswith("_secret"):
                redacted[key] = "***" if item else ""
            else:
                redacted[key] = redact_secrets(item)
        return redacted

    if isinstance(value,list):
        return [redact_secrets(item) for item in value]

    return value


def run_python(script_parts: list[str],extra_args: list[str] | None = None) -> int:
    script = ROOT_DIR.joinpath(*script_parts)
    cmd = [sys.executable,str(script)]
    if extra_args:
        cmd.extend(extra_args)

    print("$", " ".join(cmd),flush=True)
    return subprocess.run(cmd,cwd=ROOT_DIR,check=False).returncode


def run_named(name: str,args: list[str] | None = None) -> int:
    if args and args[0] == "--":
        args = args[1:]
    return run_python(COMMANDS[name],args)


def adapter_eval_name(adapter_path: str) -> str:
    return Path(adapter_path).expanduser().name or "candidate"


def eval_args_for_candidate(adapter_path: str) -> list[str]:
    name = adapter_eval_name(adapter_path)
    return [
        "--adapter","base",
        "--adapter",f"lora_v3={ROOT_DIR / 'adapters/lora_v3'}",
        "--adapter",f"{name}={adapter_path}",
    ]


def candidate_passed_eval(adapter_path: str) -> tuple[bool,str]:
    name = adapter_eval_name(adapter_path)
    if not EVAL_SUMMARY_FILE.exists():
        return False,f"eval summary 不存在: {EVAL_SUMMARY_FILE}"

    report = json.loads(EVAL_SUMMARY_FILE.read_text(encoding="utf-8"))
    ranking = report.get("ranking") or []
    if not ranking:
        return False,"eval summary 没有 ranking"

    if ranking[0] != name:
        return False,f"候选 adapter 未排名第一：ranking={' > '.join(ranking)}"

    return True,f"候选 adapter 评估通过：ranking={' > '.join(ranking)}"


def run_pipeline(args) -> int:
    if args.switch and not args.eval and not args.force_switch:
        print(
            "pipeline stopped before start: 请先使用 --eval，或显式使用 --force-switch。",
            file=sys.stderr,
        )
        return 1

    for step in PIPELINE_STEPS:
        step_args = None
        if step == "ref-logprobs":
            lora_v3 = ROOT_DIR / "adapters/lora_v3"
            if lora_v3.exists():
                step_args = ["--adapter-path", str(lora_v3)]
        code = run_named(step, step_args)
        if code != 0:
            print(f"pipeline stopped at step: {step}",file=sys.stderr)
            return code

    if args.train:
        train_args = [
            "--iters",str(args.iters),
            "--batch-size",str(args.batch_size),
            "--learning-rate",str(args.learning_rate),
            "--adapter-path",args.adapter_path,
            "--checkpoint-dir",args.checkpoint_dir,
        ]
        code = run_named("train",train_args)
        if code != 0:
            print("pipeline stopped at step: train",file=sys.stderr)
            return code

    if args.eval:
        code = run_named("eval",eval_args_for_candidate(args.adapter_path))
        if code != 0:
            print("pipeline stopped at step: eval",file=sys.stderr)
            return code

    if args.switch:
        if args.eval and not args.force_switch:
            ok,message = candidate_passed_eval(args.adapter_path)
            print(message)
            if not ok:
                print("pipeline stopped before switch: eval 未通过。",file=sys.stderr)
                return 1

        return run_named("switch",[args.adapter_path])

    return 0


def parse_args():
    config = load_config()
    training_config = config["training"]
    parser = argparse.ArgumentParser(
        description="OpenClaw LoRA/GRPO 本地 RL 全流程 CLI。"
    )
    subparsers = parser.add_subparsers(dest="command",required=True)

    subparsers.add_parser("config",help="打印当前启动加载的配置，敏感字段会脱敏。")

    for name in COMMANDS:
        sub = subparsers.add_parser(name)
        sub.add_argument("args",nargs=argparse.REMAINDER)

    pipeline = subparsers.add_parser(
        "pipeline",
        help="顺序执行 export -> build-groups -> expand -> ref-logprobs -> prepare，可选 train/eval/switch。",
    )
    pipeline.add_argument("--train",action="store_true")
    pipeline.add_argument("--eval",action="store_true")
    pipeline.add_argument("--switch",action="store_true")
    pipeline.add_argument("--force-switch",action="store_true")
    pipeline.add_argument("--iters",type=int,default=int(training_config.get("iters",10)))
    pipeline.add_argument("--batch-size",type=int,default=int(training_config.get("batch_size",1)))
    pipeline.add_argument("--learning-rate",type=float,default=float(training_config.get("learning_rate",1e-6)))
    pipeline.add_argument("--adapter-path",default=training_config.get("adapter_path","adapters/openclaw_lora"))
    pipeline.add_argument("--checkpoint-dir",default=training_config.get("checkpoint_dir","adapters/openclaw_lora_checkpoints"))

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "config":
        print(json.dumps(redact_secrets(load_config()),ensure_ascii=False,indent=2))
        return

    if args.command == "pipeline":
        raise SystemExit(run_pipeline(args))

    raise SystemExit(run_named(args.command,args.args))


if __name__ == "__main__":
    main()
