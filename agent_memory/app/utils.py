import json
import re
import uuid
from datetime import UTC, datetime, timedelta
from typing import Iterable


TECH_TERMS = {
    "lora",
    "sft",
    "grpo",
    "mlx",
    "mlx-lm",
    "adapter",
    "qwen",
    "fastapi",
    "sqlite",
    "fts5",
    "python",
    "jsonl",
    "pytest",
    "ttl",
    "api",
}

CHINESE_TERMS = {
    "过拟合",
    "量化",
    "微调",
    "验证集",
    "训练集",
    "学习率",
    "记忆",
    "检索",
    "偏好",
    "风格",
    "回答方式",
    "中文",
    "简洁",
    "项目",
    "仓库",
    "配置",
    "模型",
    "流程",
    "步骤",
    "上下文",
    "注入",
    "知识点",
}

STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "to",
    "of",
    "and",
    "or",
    "in",
    "on",
    "for",
    "with",
    "this",
    "that",
    "it",
    "how",
    "what",
    "why",
    "请",
    "帮我",
    "一下",
    "这个",
    "那个",
    "我们",
    "你",
    "我",
    "的",
    "了",
    "和",
    "是",
    "在",
    "用",
}


def new_id() -> str:
    return uuid.uuid4().hex


def utc_now() -> datetime:
    return datetime.now(UTC)


def to_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def parse_datetime(value: str | datetime | None) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value,datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def expires_from_ttl(ttl_days: int | None,now: datetime | None = None) -> datetime | None:
    if ttl_days is None:
        return None
    if ttl_days <= 0:
        return utc_now() - timedelta(seconds=1)
    return (now or utc_now()) + timedelta(days=ttl_days)


def json_dumps_list(values: Iterable[str] | None) -> str:
    return json.dumps(list(values or []),ensure_ascii=False)


def json_loads_list(value: str | None) -> list[str]:
    if not value:
        return []
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(data,list):
        return []
    return [str(item) for item in data if str(item).strip()]


def normalize_token(value: str) -> str:
    return value.strip().lower()


def dedupe_keep_order(values: Iterable[str]) -> list[str]:
    seen = set()
    output = []
    for value in values:
        text = normalize_token(str(value))
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)
    return output


def extract_keywords(text: str,manual_keywords: Iterable[str] | None = None) -> list[str]:
    candidates: list[str] = []
    source = str(text or "")
    lower = source.lower()

    for term in TECH_TERMS:
        if term in lower:
            candidates.append(term)

    for term in CHINESE_TERMS:
        if term in source:
            candidates.append(term)

    for match in re.findall(r"[A-Za-z][A-Za-z0-9_.+-]{1,}",source):
        token = normalize_token(match)
        if token not in STOPWORDS and len(token) > 1:
            candidates.append(token)

    for match in re.findall(r"[\u4e00-\u9fff]{2,8}",source):
        if match not in STOPWORDS:
            candidates.append(match)

    if manual_keywords:
        candidates.extend(str(item) for item in manual_keywords)

    return dedupe_keep_order(candidates)


def memory_is_expired(expires_at: datetime | str | None,now: datetime | None = None) -> bool:
    parsed = parse_datetime(expires_at)
    if parsed is None:
        return False
    return parsed <= (now or utc_now())


def clamp01(value: float) -> float:
    return max(0.0,min(1.0,float(value)))
