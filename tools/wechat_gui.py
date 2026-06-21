import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class WeChatAction:
    target: str
    message: str
    send: bool = False


def applescript_quote(value: str) -> str:
    return '"' + value.replace("\\","\\\\").replace('"','\\"') + '"'


def build_wechat_applescript(action: WeChatAction) -> str:
    target = applescript_quote(action.target)
    message = applescript_quote(action.message)
    send_line = "key code 36" if action.send else "-- draft only"
    return f"""
tell application "WeChat" to activate
delay 0.6

tell application "System Events"
    keystroke "f" using {{command down}}
    delay 0.3
    keystroke {target}
    delay 0.8
    key code 36
    delay 0.7
    set the clipboard to {message}
    keystroke "v" using {{command down}}
    delay 0.2
    {send_line}
end tell
"""


def run_wechat_action(action: WeChatAction) -> subprocess.CompletedProcess:
    script = build_wechat_applescript(action)
    return subprocess.run(
        ["osascript","-e",script],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )


def prepare_wechat_draft(target: str,message: str) -> subprocess.CompletedProcess:
    return run_wechat_action(WeChatAction(target=target,message=message,send=False))


def send_wechat_message(target: str,message: str) -> subprocess.CompletedProcess:
    return run_wechat_action(WeChatAction(target=target,message=message,send=True))
