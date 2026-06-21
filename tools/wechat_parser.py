import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedWeChatRequest:
    matched: bool
    target: str = ""
    message: str = ""
    send: bool = False
    reason: str = ""


def strip_quotes(value: str) -> str:
    text = value.strip()
    quote_pairs = [
        ("“","”"),
        ("「","」"),
        ("『","』"),
        ('"', '"'),
        ("'", "'"),
    ]
    for left,right in quote_pairs:
        if text.startswith(left) and text.endswith(right) and len(text) >= 2:
            return text[1:-1].strip()
    return text


def parse_wechat_request(text: str) -> ParsedWeChatRequest:
    raw = text.strip()
    if not raw:
        return ParsedWeChatRequest(False,reason="empty")

    slash = parse_wechat_slash_command(raw)
    if slash.matched:
        return slash

    normalized = raw.replace("：",":")
    if not any(word in normalized for word in ["微信","群","发送","发给","发到","回"]):
        return ParsedWeChatRequest(False,reason="not a wechat request")

    patterns = [
        r"(?:微信)?(?:发给|发到)(?P<target>.+?)(?:[:：]|，|,|\s)(?P<message>.+)$",
        r"(?:给)(?P<target>.+?)(?:发微信|微信发)(?P<message>.+)$",
        r"(?:帮我)?(?:打开微信)?(?:发送|发|回)(?P<message>.+?)(?:到|给|在)(?P<target>.+?)(?:里面|里)?$",
        r"(?:帮我)?(?:打开微信)?(?:在|到|给)?(?P<target>.+?)(?:里面|里)?(?:发送|发|回)(?P<message>.+)$",
    ]
    for pattern in patterns:
        match = re.search(pattern,normalized)
        if not match:
            continue
        target = cleanup_target(match.group("target"))
        message = strip_quotes(cleanup_message(match.group("message")))
        if target and message:
            return ParsedWeChatRequest(
                matched=True,
                target=target,
                message=message,
                send=True,
                reason="natural_language",
            )

    return ParsedWeChatRequest(False,reason="parse failed")


def parse_wechat_slash_command(raw: str) -> ParsedWeChatRequest:
    if not raw.startswith(("/wechat-draft","/wechat-send")):
        return ParsedWeChatRequest(False,reason="not slash")

    send = raw.startswith("/wechat-send")
    rest = raw.split(maxsplit=1)
    if len(rest) < 2:
        return ParsedWeChatRequest(False,reason="missing args")

    body = rest[1].strip()
    target = ""
    message = ""
    if " " in body:
        target,message = body.split(" ",1)
    if "|" in body:
        left,right = body.split("|",1)
        target = left.strip()
        message = right.strip()
    if ":" in body:
        left,right = body.split(":",1)
        target = left.strip()
        message = right.strip()

    target = cleanup_target(target)
    message = strip_quotes(cleanup_message(message))
    return ParsedWeChatRequest(
        matched=bool(target and message),
        target=target,
        message=message,
        send=send,
        reason="slash" if target and message else "missing target or message",
    )


def cleanup_target(value: str) -> str:
    text = strip_quotes(value)
    prefixes = ["微信群","群聊","群","联系人","微信"]
    for prefix in prefixes:
        if text.startswith(prefix) and len(text) > len(prefix):
            text = text[len(prefix):].strip()
    return text.strip(" ：:，,。.")


def cleanup_message(value: str) -> str:
    text = value.strip()
    for prefix in ["消息", "内容", "说", "一下"]:
        if text.startswith(prefix) and len(text) > len(prefix):
            text = text[len(prefix):].strip()
    return text.strip(" ：:，,。.")
