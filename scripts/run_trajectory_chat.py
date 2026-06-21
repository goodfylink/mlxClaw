import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from policy.model_manager import ModelManager
from judge.external_judge_client import ExternalJudgeClient
from proxy.chat_handler import ChatHandler
from runtime_config import load_config
from scripts.chat_slash_commands import (
    ChatRuntimeState,
    handle_common_command,
    handle_wechat_request,
    print_help,
)


def parse_args():
    chat_config = load_config()["chat"]
    parser = argparse.ArgumentParser(
        description="本地对话入口：生成回复、记录 trajectory，并在下一轮触发 PRM 打分。"
    )
    parser.add_argument(
        "--conversation-id",
        default=chat_config.get("conversation_id","local_cli_conversation"),
        help="写入 trajectory 数据库的 conversation_id。",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config()
    retrieval_config = config.get("retrieval",{})
    messaging_config = config.get("messaging",{})
    model_manager = ModelManager()
    judge_client = ExternalJudgeClient()
    handler = ChatHandler(
        model_manager=model_manager,
        judge_client=judge_client
    )
    state = ChatRuntimeState(mode=handler.chat_config.get("default_mode","default"))

    print("输入 /h 查看命令提示。")
    print(f"conversation_id: {args.conversation_id}")
    print(f"mode: {state.mode}")
    print("注意：第 1 轮只会创建 pending；第 2 轮开始会评价上一轮。\n")
    print_help(auto=False)

    try:
        while True:
            user_message = input("User: ").strip()

            if user_message.lower() in {"exit", "quit", "/exit", "/quit", "/q"}:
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
                if handle_common_command(
                        user_message,
                        handler,
                        model_manager,
                        state,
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
    except KeyboardInterrupt:
        pass
    finally:
        handler.score_and_close_remaining_pending(args.conversation_id)


if __name__ == "__main__":
    main()
