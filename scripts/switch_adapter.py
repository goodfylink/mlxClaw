import argparse
import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from runtime_config import load_config, resolve_project_path

CURRENT_ADAPTER_FILE = ROOT_DIR / "current_adapter.txt"


def resolve_adapter_path(path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path

    direct = ROOT_DIR / path
    if direct.exists():
        return direct

    adapter_dir = ROOT_DIR / "adapters" / path
    if adapter_dir.exists():
        return adapter_dir

    return direct


def validate_adapter(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"adapter 目录不存在: {path}")

    missing = [
        name for name in ["adapter_config.json","adapters.safetensors"]
        if not (path / name).exists()
    ]
    if missing:
        raise FileNotFoundError(f"adapter 缺少必要文件 {missing}: {path}")


def adapter_eval_name(adapter: str,path: Path | None) -> str:
    if adapter.strip() == "base":
        return "base"
    if path is None:
        return "base"
    return path.expanduser().name or "candidate"


def eval_passed(adapter_name: str,summary_file: Path) -> tuple[bool,str]:
    if not summary_file.exists():
        return False,f"eval summary 不存在: {summary_file}"

    report = json.loads(summary_file.read_text(encoding="utf-8"))
    ranking = report.get("ranking") or []
    if not ranking:
        return False,"eval summary 没有 ranking"
    if ranking[0] != adapter_name:
        return False,f"adapter 未排名第一：ranking={' > '.join(ranking)}"

    return True,f"adapter 评估通过：ranking={' > '.join(ranking)}"


def adapter_text(path: Path,absolute: bool) -> str:
    if absolute:
        return str(path)

    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def parse_args():
    config = load_config()
    switch_config = config.get("adapter_switch",{})
    parser = argparse.ArgumentParser(description="切换 current_adapter.txt。")
    parser.add_argument(
        "adapter",
        help="adapter 路径、adapters/ 下版本名，或 base。",
    )
    parser.add_argument("--absolute",action="store_true")
    parser.add_argument(
        "--require-eval",
        action="store_true",
        default=bool(switch_config.get("require_eval",False)),
        help="要求目标 adapter 在 eval summary 中排名第一。",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="跳过 --require-eval 保护。",
    )
    parser.add_argument(
        "--eval-summary",
        type=Path,
        default=resolve_project_path(
            switch_config.get("summary_file","data_rl/eval_adapter_summary.json")
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将写入的值，不修改 current_adapter.txt。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.adapter.strip() == "base":
        path = None
        value = "base"
    else:
        path = resolve_adapter_path(Path(args.adapter))
        validate_adapter(path)
        value = adapter_text(path,args.absolute)

    adapter_name = adapter_eval_name(args.adapter,path)
    if args.require_eval and not args.force:
        ok,message = eval_passed(adapter_name,args.eval_summary)
        print(message)
        if not ok:
            raise SystemExit(1)

    if args.dry_run:
        print(f"would write: {value}")
        return

    CURRENT_ADAPTER_FILE.write_text(value + "\n",encoding="utf-8")
    print(f"current_adapter.txt -> {value}")


if __name__ == "__main__":
    main()
