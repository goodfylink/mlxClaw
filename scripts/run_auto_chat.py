import argparse
import contextlib
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0,str(ROOT_DIR))

from judge.external_judge_client import ExternalJudgeClient
from policy.model_manager import ModelManager
from proxy.chat_handler import ChatHandler
from runtime_config import load_config, resolve_project_path
from scripts.chat_slash_commands import (
    ChatRuntimeState,
    handle_common_command,
    handle_wechat_request,
    print_help,
)
from storage.trajectory_store import TrajectoryStore
from trainer.grpo_scheduler import SchedulerConfig, decide, decision_to_json


def scheduler_config_from_runtime(config: dict) -> SchedulerConfig:
    scheduler = config["scheduler"]
    return SchedulerConfig(
        sample_file=resolve_project_path(scheduler.get("sample_file","data_rl/grpo_samples_with_ref.jsonl")),
        min_samples=int(scheduler.get("min_samples",16)),
        sleep_start=str(scheduler.get("sleep_start","23:00")),
        sleep_end=str(scheduler.get("sleep_end","07:00")),
        idle_threshold_minutes=int(scheduler.get("idle_threshold_minutes",30)),
        calendar_command=scheduler.get("calendar_command"),
        calendar_env_var=str(scheduler.get("calendar_env_var","AGENT_IN_MEETING")),
    )


def pipeline_command(
        config: dict,
        eval_before_switch: bool,
        force_switch: bool,
        training_overrides: dict | None = None,
) -> list[str]:
    training = dict(config["training"])
    if training_overrides:
        training.update(training_overrides)
    cmd = [
        sys.executable,
        str(ROOT_DIR / "cli.py"),
        "pipeline",
        "--train",
        "--switch",
        "--adapter-path",
        str(training.get("adapter_path","adapters/openclaw_lora")),
        "--checkpoint-dir",
        str(training.get("checkpoint_dir","adapters/openclaw_lora_checkpoints")),
        "--iters",
        str(training.get("iters",10)),
        "--batch-size",
        str(training.get("batch_size",1)),
        "--learning-rate",
        str(training.get("learning_rate",1e-6)),
    ]

    if eval_before_switch:
        cmd.append("--eval")
    else:
        cmd.append("--force-switch")

    if force_switch and "--force-switch" not in cmd:
        cmd.append("--force-switch")

    return cmd


def parse_toggle(parts: list[str],current: bool) -> bool:
    if len(parts) == 1:
        return not current

    value = parts[1].strip().lower()
    if value in {"1","true","yes","y","on"}:
        return True
    if value in {"0","false","no","n","off"}:
        return False

    raise ValueError("参数必须是 on/off/true/false")


class AutoTrainer:
    def __init__(self,model_manager: ModelManager,args):
        self.model_manager = model_manager
        self.args = args
        self.config = load_config()
        self.auto_config = self.config["auto_training"]
        self.eval_before_switch = bool(self.auto_config.get("eval_before_switch",True))
        self.force_switch = bool(self.auto_config.get("force_switch",False)) or bool(
            self.args.force_switch
        )
        self.training_overrides = {}
        self.scheduler_config = scheduler_config_from_runtime(self.config)
        self.stop_event = threading.Event()
        self.training_lock = threading.Lock()
        self.last_attempt_at = 0.0
        self.thread: threading.Thread | None = None
        self.log_path = resolve_project_path("data_rl/scheduler.log")
        self.log_path.parent.mkdir(parents=True,exist_ok=True)
        self.logger = logging.getLogger(f"openclaw.auto_trainer.{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        handler = logging.FileHandler(self.log_path,encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s"
        ))
        self.logger.addHandler(handler)

    @property
    def enabled(self) -> bool:
        return bool(self.auto_config.get("enabled",True)) and not self.args.no_auto_train

    def start(self):
        if not self.enabled:
            print("auto training: disabled",flush=True)
            self.logger.info("auto training: disabled")
            return

        self.thread = threading.Thread(target=self._run_loop,daemon=True)
        self.thread.start()
        print(
            "auto training: enabled "
            f"(poll={self.args.poll_seconds}s, "
            f"idle_threshold={self.scheduler_config.idle_threshold_minutes}m)",
            flush=True,
        )
        self.logger.info(
            "auto training: enabled poll=%ss idle_threshold=%sm log=%s",
            self.args.poll_seconds,
            self.scheduler_config.idle_threshold_minutes,
            self.log_path,
        )

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)

    def _run_loop(self):
        while not self.stop_event.wait(self.args.poll_seconds):
            try:
                self.maybe_train(background=True)
            except Exception as exc:
                self.logger.exception("auto training loop error: %s",exc)

    def _emit(self,message: str,verbose: bool = False):
        self.logger.info(message)
        if verbose:
            print(message,flush=True)

    def maybe_train(
            self,
            force: bool = False,
            verbose: bool = False,
            background: bool = False,
    ):
        if self.training_lock.locked():
            if verbose:
                self._emit("auto training skipped: training already running",verbose)
            elif background:
                self._emit("auto training skipped: training already running")
            return

        cooldown_seconds = int(self.auto_config.get("cooldown_seconds",3600))
        now = time.time()
        cooldown_remaining = max(0.0,cooldown_seconds - (now - self.last_attempt_at))
        if not force and cooldown_remaining > 0:
            if verbose or background:
                self._emit(
                    f"auto training skipped: cooldown {cooldown_remaining:.0f}s remaining",
                    verbose,
                )
            return

        decision = decide(self.scheduler_config)
        store = TrajectoryStore()
        judged_count = len(
            store.load_judged_samples(limit=self.scheduler_config.min_samples)
        )
        if self.args.print_decisions or verbose or background:
            self._emit(
                "\nauto training decision:\n"
                f"{decision_to_json(decision)}\n"
                f"judged trajectory samples: {judged_count}\n"
                f"force: {force}",
                verbose,
            )

        batch_full = (
            decision.sample_count >= self.scheduler_config.min_samples
            or judged_count >= self.scheduler_config.min_samples
        )
        has_training_window = bool(decision.reasons)

        if not force and not (batch_full and has_training_window):
            if verbose or background:
                blockers = []
                if not batch_full:
                    blockers.append(
                        "batch_not_full: "
                        f"grpo_samples={decision.sample_count}, "
                        f"judged={judged_count}, "
                        f"min_samples={self.scheduler_config.min_samples}"
                    )
                if not has_training_window:
                    blockers.append("no_training_window")
                self._emit(
                    "auto training skipped: " + "; ".join(blockers),
                    verbose,
                )
            return

        with self.training_lock:
            self.last_attempt_at = time.time()
            cmd = pipeline_command(
                self.config,
                eval_before_switch=self.eval_before_switch,
                force_switch=self.force_switch,
                training_overrides=self.training_overrides,
            )
            self._emit("\nauto training command: " + " ".join(cmd),verbose)

            if self.args.dry_run_train:
                self._emit("dry-run-train enabled; command not executed.",verbose)
                return

            if background and not verbose:
                with self.log_path.open("a",encoding="utf-8") as log_file:
                    result = subprocess.run(
                        cmd,
                        cwd=ROOT_DIR,
                        check=False,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                    )
            else:
                result = subprocess.run(cmd,cwd=ROOT_DIR,check=False)
            if result.returncode != 0:
                self._emit(
                    f"auto training failed: exit_code={result.returncode}; "
                    "keep current sampling client.",
                    verbose,
                )
                return

            timeout_seconds = float(self.auto_config.get("hot_reload_timeout_seconds",120))
            if background and not verbose:
                with self.log_path.open("a",encoding="utf-8") as log_file:
                    with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
                        ok,client,message = self.model_manager.reload_current_atomically(
                            timeout_seconds=timeout_seconds
                        )
            else:
                ok,client,message = self.model_manager.reload_current_atomically(
                    timeout_seconds=timeout_seconds
                )
            self._emit(message,verbose)
            self._emit(f"current sampling client: {client.adapter_version}",verbose)
            if not ok:
                self._emit("hot reload failed; keep old sampling client.",verbose)

    def set_eval_before_switch(self,value: bool):
        self.eval_before_switch = value
        print(f"auto eval_before_switch: {self.eval_before_switch}",flush=True)

    def set_force_switch(self,value: bool):
        self.force_switch = value
        print(f"auto force_switch: {self.force_switch}",flush=True)

    def print_train_params(self):
        training = dict(self.config["training"])
        training.update(self.training_overrides)
        print(f"auto eval_before_switch: {self.eval_before_switch}")
        print(f"auto force_switch: {self.force_switch}")
        for key in [
            "adapter_path",
            "checkpoint_dir",
            "iters",
            "batch_size",
            "learning_rate",
        ]:
            suffix = " (override)" if key in self.training_overrides else ""
            print(f"{key}: {training.get(key)}{suffix}")

    def set_train_param(self,key: str,value: str):
        aliases = {
            "iters": "iters",
            "steps": "iters",
            "batch": "batch_size",
            "batch_size": "batch_size",
            "lr": "learning_rate",
            "learning_rate": "learning_rate",
            "adapter": "adapter_path",
            "adapter_path": "adapter_path",
            "checkpoint": "checkpoint_dir",
            "checkpoint_dir": "checkpoint_dir",
        }
        canonical_key = aliases.get(key)
        if canonical_key is None:
            print("可设置训练参数：iters, batch_size, learning_rate, adapter_path, checkpoint_dir")
            return

        try:
            if canonical_key in {"iters","batch_size"}:
                parsed = int(value)
                if parsed <= 0:
                    raise ValueError("必须 > 0")
            elif canonical_key == "learning_rate":
                parsed = float(value)
                if parsed <= 0:
                    raise ValueError("必须 > 0")
            else:
                parsed = value
        except ValueError as exc:
            print(f"训练参数值无效：{exc}")
            return

        self.training_overrides[canonical_key] = parsed
        print(f"已设置训练参数 {canonical_key} = {parsed}")


def parse_args():
    config = load_config()
    chat = config["chat"]
    scheduler = config["scheduler"]
    parser = argparse.ArgumentParser(
        description="对话 + trajectory 收集 + 后台自动 GRPO 训练 + 成功后热更新 adapter。"
    )
    parser.add_argument(
        "--conversation-id",
        default=chat.get("conversation_id","local_cli_conversation"),
        help="写入 trajectory 数据库的 conversation_id。",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=int(scheduler.get("poll_seconds",300)),
        help="后台自动训练检查间隔。",
    )
    parser.add_argument(
        "--no-auto-train",
        action="store_true",
        help="只对话和收集数据，不启动后台训练线程。",
    )
    parser.add_argument(
        "--dry-run-train",
        action="store_true",
        help="满足训练条件时只打印 pipeline 命令，不实际训练。",
    )
    parser.add_argument(
        "--force-switch",
        action="store_true",
        help="自动训练后强制切换 adapter，跳过评估保护。",
    )
    parser.add_argument(
        "--print-decisions",
        action="store_true",
        help="每次后台轮询时打印 scheduler 决策。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()
    retrieval_config = config.get("retrieval",{})
    messaging_config = config.get("messaging",{})
    model_manager = ModelManager()
    judge_client = ExternalJudgeClient()
    handler = ChatHandler(model_manager=model_manager,judge_client=judge_client)
    state = ChatRuntimeState(mode=handler.chat_config.get("default_mode","default"))
    auto_trainer = AutoTrainer(model_manager,args)
    auto_trainer.start()

    print("输入 /h 查看命令提示。")
    print(f"conversation_id: {args.conversation_id}")
    print(f"mode: {state.mode}")
    print("注意：第 1 轮只会创建 pending；第 2 轮开始会评价上一轮。\n")
    print_help(auto=True)

    try:
        while True:
            user_message = input("User: ").strip()

            if user_message.lower() in {"exit","quit","/exit","/quit","/q"}:
                break

            if not user_message:
                continue

            is_retrieval_prefix = user_message.startswith(
                str(retrieval_config.get("force_search_prefix","/search "))
            ) or user_message.startswith(
                str(retrieval_config.get("disable_search_prefix","/no-search "))
            )
            if user_message.startswith("/") and not is_retrieval_prefix:
                if handle_wechat_request(user_message,messaging_config):
                    continue
                parts = user_message.split()
                command = parts[0].lower()

                if command in {"/t","/train","/train-now"}:
                    auto_trainer.maybe_train(verbose=True)
                    continue

                if command in {"/tf","/train-force"}:
                    auto_trainer.maybe_train(force=True,verbose=True)
                    continue

                if command in {"/e","/eval"}:
                    try:
                        auto_trainer.set_eval_before_switch(
                            parse_toggle(parts,auto_trainer.eval_before_switch)
                        )
                    except ValueError as exc:
                        print(exc)
                    continue

                if command == "/force":
                    try:
                        auto_trainer.set_force_switch(
                            parse_toggle(parts,auto_trainer.force_switch)
                        )
                    except ValueError as exc:
                        print(exc)
                    continue

                if command in {"/tp","/train-params"}:
                    auto_trainer.print_train_params()
                    continue

                if command in {"/ts","/train-set"}:
                    if len(parts) < 3:
                        print("用法：/ts iters 20 或 /ts lr 1e-6")
                        continue
                    auto_trainer.set_train_param(parts[1]," ".join(parts[2:]))
                    continue

                if handle_common_command(
                        user_message,
                        handler,
                        model_manager,
                        state,
                        auto=True,
                        conversation_id=args.conversation_id,
                ):
                    continue

                print("未知命令。输入 /h 查看帮助。")
                continue

            if handle_wechat_request(user_message,messaging_config):
                continue

            assistant_response = handler.handle_user_message(
                conversation_id=args.conversation_id,
                user_message=user_message,
                mode=state.mode,
                runtime_overrides=state.overrides,
            )

            print("\nAssistant:")
            print(assistant_response)
            print()
    finally:
        handler.score_and_close_remaining_pending(args.conversation_id)
        auto_trainer.stop()


if __name__ == "__main__":
    main()
