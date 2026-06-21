from dataclasses import dataclass, field

from tools.wechat_gui import WeChatAction, run_wechat_action
from tools.wechat_parser import ParsedWeChatRequest, parse_wechat_request


PARAM_ALIASES = {
    "temp": "temperature",
    "temperature": "temperature",
    "tokens": "max_new_tokens",
    "max_tokens": "max_new_tokens",
    "max_new_tokens": "max_new_tokens",
    "repeat_ngram": "repeat_ngram_size",
    "repeat_ngram_size": "repeat_ngram_size",
    "repeat_count": "max_repeated_ngram_count",
    "max_repeated_ngram_count": "max_repeated_ngram_count",
    "repeat_min": "min_tokens_before_repeat_check",
    "min_tokens_before_repeat_check": "min_tokens_before_repeat_check",
    "context": "context_turns",
    "ctx": "context_turns",
    "context_turns": "context_turns",
}

PARAM_TYPES = {
    "temperature": float,
    "max_new_tokens": int,
    "repeat_ngram_size": int,
    "max_repeated_ngram_count": int,
    "min_tokens_before_repeat_check": int,
    "context_turns": int,
}


@dataclass
class ChatRuntimeState:
    mode: str
    overrides: dict = field(default_factory=dict)


def print_help(auto: bool = False):
    print("可用命令：")
    print("  /h, /help                 显示帮助")
    print("  /m, /mode                 查看模式")
    print("  /m detailed               切换模式：default/detailed/concise/repair")
    print("  /p, /params               查看当前生成参数")
    print("  /set temp 0.2             临时修改生成参数")
    print("  /set tokens 500           临时修改最大生成 token")
    print("  /c, /context              查看上下文轮数")
    print("  /c 6                      临时修改上下文轮数")
    print("  /reset, /r                清空临时参数，保留当前模式")
    print("  /s adapter_path           热切 adapter，例如 /s adapters/lora_v3")
    print("  /wechat-draft 群名|消息   打开微信并粘贴草稿，不发送")
    print("  /wechat-send 群名|消息    确认后发送微信消息")
    if auto:
        print("  /t, /train                立即检查并触发自动训练")
        print("  /tf, /train-force         强制训练一次，跳过窗口和 cooldown")
        print("  /e, /eval                 切换自动训练后是否先评估")
        print("  /force                    切换自动训练后是否强制 switch")
        print("  /tp, /train-params        查看训练参数和 eval/switch 设置")
        print("  /ts iters 20              临时修改训练参数")
    print("  /q, /exit                 退出")


def handle_wechat_request(
        user_message: str,
        messaging_config: dict | None = None,
) -> bool:
    parsed = parse_wechat_request(user_message)
    if not parsed.matched:
        return False

    config = (messaging_config or {}).get("wechat_gui",{})
    if not bool(config.get("enabled",True)):
        print("微信 GUI 自动化未启用。")
        return True

    execute_wechat_action(
        parsed=parsed,
        require_confirmation=bool(config.get("require_confirmation",True)),
    )
    return True


def execute_wechat_action(
        parsed: ParsedWeChatRequest,
        require_confirmation: bool = True,
):
    action = WeChatAction(
        target=parsed.target,
        message=parsed.message,
        send=parsed.send,
    )
    mode = "发送" if action.send else "粘贴草稿"
    print(f"准备通过微信{mode}：")
    print(f"目标：{action.target}")
    print("内容：")
    print(action.message)

    if require_confirmation:
        answer = input("确认执行？输入 yes 继续：").strip().lower()
        if answer not in {"yes","y"}:
            print("已取消微信操作。")
            return

    result = run_wechat_action(action)
    if result.returncode == 0:
        print("微信操作已执行。")
        if not action.send:
            print("当前只是草稿，未自动发送。")
        return

    print("微信操作失败。")
    detail = (result.stderr or result.stdout or "").strip()
    if detail:
        print(detail)
    print("请确认微信已登录，并在 macOS 隐私与安全性中允许 Terminal/Python 控制电脑。")


def print_modes(handler,state: ChatRuntimeState):
    print("可用模式：")
    for name,config in handler.available_modes().items():
        marker = "*" if name == state.mode else " "
        description = config.get("description","")
        print(f"{marker} {name}: {description}")


def print_params(handler,state: ChatRuntimeState):
    config = handler.resolve_runtime_config(state.mode,state.overrides)
    print(f"mode: {state.mode}")
    for key in [
        "temperature",
        "max_new_tokens",
        "repeat_ngram_size",
        "max_repeated_ngram_count",
        "min_tokens_before_repeat_check",
        "context_turns",
    ]:
        suffix = " (override)" if key in state.overrides else ""
        print(f"{key}: {config.get(key)}{suffix}")


def parse_param_value(key: str,value: str):
    param_type = PARAM_TYPES[key]
    parsed = param_type(value)
    if key == "temperature" and parsed < 0:
        raise ValueError("temperature 必须 >= 0")
    if key != "temperature" and parsed < 0:
        raise ValueError(f"{key} 必须 >= 0")
    return parsed


def set_param(state: ChatRuntimeState,key: str,value: str):
    canonical_key = PARAM_ALIASES.get(key)
    if canonical_key is None:
        allowed = ", ".join(sorted(PARAM_ALIASES))
        print(f"未知参数：{key}")
        print(f"可设置参数：{allowed}")
        return

    try:
        state.overrides[canonical_key] = parse_param_value(canonical_key,value)
    except ValueError as exc:
        print(f"参数值无效：{exc}")
        return

    print(f"已设置 {canonical_key} = {state.overrides[canonical_key]}")


def handle_common_command(
        user_message: str,
        handler,
        model_manager,
        state: ChatRuntimeState,
        auto: bool = False,
        conversation_id: str | None = None,
) -> bool:
    parts = user_message.split()
    command = parts[0].lower()

    if command in {"/h","/help","/?"}:
        print_help(auto=auto)
        return True

    if command in {"/m","/mode"}:
        if len(parts) == 1:
            print_modes(handler,state)
            return True

        requested_mode = parts[1]
        if requested_mode not in handler.available_modes():
            print(f"未知模式：{requested_mode}")
            print("输入 /m 查看可用模式。")
            return True

        state.mode = requested_mode
        state.overrides.clear()
        print(f"已切换模式：{state.mode}")
        print_params(handler,state)
        return True

    if command in {"/p","/params"}:
        print_params(handler,state)
        return True

    if command in {"/c","/context"}:
        if len(parts) == 1:
            config = handler.resolve_runtime_config(state.mode,state.overrides)
            print(f"context_turns: {config.get('context_turns')}")
            return True
        set_param(state,"context_turns",parts[1])
        return True

    if command in {"/set","/param"}:
        if len(parts) < 3:
            print("用法：/set temp 0.2 或 /set tokens 500")
            return True
        set_param(state,parts[1],parts[2])
        return True

    if command in {"/r","/reset"}:
        if conversation_id is not None:
            handler.score_and_close_remaining_pending(conversation_id)
        state.overrides.clear()
        print("已清空临时参数。")
        print_params(handler,state)
        return True

    if command in {"/s","/switch"}:
        if len(parts) < 2:
            print("用法：/s adapters/openclaw_lora")
            return True
        adapter_path = " ".join(parts[1:]).strip()
        ok,client,message = model_manager.hot_swap_adapter(adapter_path)
        print(message)
        print(f"当前 sampling client: {client.adapter_version}")
        if not ok:
            print("热切失败，线上仍保持旧 client。")
        return True

    return False
