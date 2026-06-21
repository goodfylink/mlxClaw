import json
import os
from functools import lru_cache
from copy import deepcopy
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_FILE = ROOT_DIR / "openclaw_config.json"


DEFAULT_CONFIG: dict[str,Any] = {
    "model": {
        "name": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    },
    "judge": {
        "base_url": "https://api.quwenai.cn/v1",
        "api_key": "",
        "model": "gpt-4.1-mini",
        "votes": 3,
        "temperature": 0.2,
        "request_timeout_seconds": 60,
        "debug_logs": False,
        "min_confidence": 0.5,
    },
    "chat": {
        "conversation_id": "local_cli_conversation",
        "default_mode": "default",
        "context_turns": 4,
        "max_new_tokens": 200,
        "temperature": 0.3,
        "system_prompt": (
            "你是一个严谨的 AI 微调老师。回答要准确、具体、分点清楚；"
            "不要重复同一句话或同一短语；不知道时直接说明不确定。"
        ),
        "repeat_ngram_size": 8,
        "max_repeated_ngram_count": 3,
        "min_tokens_before_repeat_check": 32,
        "modes": {
            "default": {
                "description": "默认严谨回答模式。",
            },
            "detailed": {
                "description": "更详细解释，适合概念、原理、优缺点。",
                "max_new_tokens": 320,
                "temperature": 0.25,
                "system_prompt": (
                    "你是一个严谨的 AI 微调老师。回答要准确、具体、分点清楚；"
                    "先给结论，再解释原理、步骤、优缺点和例子；"
                    "不要重复同一句话或同一短语；不知道时直接说明不确定。"
                ),
            },
            "concise": {
                "description": "简洁回答，适合快速问答。",
                "max_new_tokens": 120,
                "temperature": 0.2,
                "system_prompt": (
                    "你是一个严谨的 AI 微调老师。用简洁中文回答；"
                    "优先给直接结论和必要要点；不要重复。"
                ),
            },
            "repair": {
                "description": "纠错改进模式，适合用户指出回答错误或重复后使用。",
                "max_new_tokens": 260,
                "temperature": 0.2,
                "system_prompt": (
                    "你是一个严谨的 AI 微调老师。用户指出问题时，先承认并修正；"
                    "重新给出准确答案，避免重复、空泛和循环表达；"
                    "必要时说明上一版哪里错了。"
                ),
            },
        },
    },
    "scheduler": {
        "sample_file": "data_rl/grpo_samples_with_ref.jsonl",
        "min_samples": 16,
        "sleep_start": "23:00",
        "sleep_end": "07:00",
        "idle_threshold_minutes": 30,
        "calendar_command": None,
        "calendar_env_var": "AGENT_IN_MEETING",
        "poll_seconds": 300,
    },
    "retrieval": {
        "enabled": False,
        "decision_mode": "model",
        "decision_model": "local",
        "default_when_uncertain": False,
        "decision_max_tokens": 96,
        "decision_temperature": 0.0,
        "max_results": 5,
        "max_snippet_chars": 1200,
        "max_context_chars": 4000,
        "timeout_seconds": 10,
        "search_provider": "duckduckgo",
        "force_search_prefix": "/search ",
        "disable_search_prefix": "/no-search ",
    },
    "memory": {
        "enabled": True,
        "db_path": "agent_memory/data/memory.db",
        "project_id": "mlx_lora_demo",
        "memory_first_enabled": True,
        "memory_first_forced_search": False,
        "memory_top_k": 5,
        "memory_min_score": 6.0,
        "memory_min_confidence": 0.6,
        "memory_min_keyword_coverage": 0.35,
        "memory_first_types": [
            "retrieved_knowledge",
            "project_state",
            "procedural_memory",
            "semantic_fact",
        ],
        "cache_search_results": True,
        "search_cache_ttl_days": 30,
        "search_cache_confidence": 0.72,
        "search_cache_importance": 0.55,
        "search_cache_max_results": 5,
    },
    "skills": {
        "enabled": True,
        "dir": "skills",
        "skill_top_k": 3,
        "selection_mode": "model",
        "selection_max_new_tokens": 96,
        "selection_temperature": 0.0,
        "evolve_enabled": True,
        "evolve_min_failure_reward": 0,
        "max_new_skills": 3,
        "categories": ["general","coding","research","security","data","common_mistakes"],
        "clear_queue_on_evolve": True,
        "queue_files": [
            "data_rl/conversation_samples.jsonl",
            "data_rl/grpo_groups.jsonl",
            "data_rl/grpo_samples.jsonl",
            "data_rl/grpo_samples_with_ref.jsonl",
        ],
        "filter_stale_generations": True,
    },
    "training": {
        "adapter_path": "adapters/openclaw_lora",
        "checkpoint_dir": "adapters/openclaw_lora_checkpoints",
        "iters": 10,
        "batch_size": 1,
        "learning_rate": 1e-6,
        "report_every": 1,
        "save_every": 10,
        "shuffle": False,
        "quality_guard": {
            "enabled": True,
            "min_effective_samples": 2,
            "min_positive_samples": 1,
            "min_negative_samples": 1,
            "min_active_tokens": 1,
        },
    },
    "adapter_switch": {
        "require_eval": False,
        "summary_file": "data_rl/eval_adapter_summary.json",
    },
    "messaging": {
        "wechat_gui": {
            "enabled": True,
            "require_confirmation": True,
        },
    },
    "auto_training": {
        "enabled": True,
        "eval_before_switch": True,
        "force_switch": False,
        "hot_reload_timeout_seconds": 120,
        "cooldown_seconds": 3600,
    },
}


def strip_json_comments(text: str) -> str:
    output = []
    index = 0
    in_string = False
    escape = False

    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""

        if in_string:
            output.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue

        if char == '"':
            in_string = True
            output.append(char)
            index += 1
            continue

        if char == "/" and next_char == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue

        if char == "/" and next_char == "*":
            index += 2
            while index + 1 < len(text) and not (text[index] == "*" and text[index + 1] == "/"):
                output.append("\n" if text[index] in "\r\n" else " ")
                index += 1
            index += 2
            continue

        output.append(char)
        index += 1

    return "".join(output)


def deep_merge(base: dict[str,Any],override: dict[str,Any]) -> dict[str,Any]:
    result = deepcopy(base)
    for key,value in override.items():
        if isinstance(value,dict) and isinstance(result.get(key),dict):
            result[key] = deep_merge(result[key],value)
        else:
            result[key] = value
    return result


def config_path(path: str | Path | None = None) -> Path:
    if path is None:
        path = os.getenv("OPENCLAW_CONFIG") or DEFAULT_CONFIG_FILE

    resolved = Path(path).expanduser()
    return resolved if resolved.is_absolute() else ROOT_DIR / resolved


@lru_cache(maxsize=8)
def _load_config_cached(path_text: str) -> dict[str,Any]:
    path = Path(path_text)
    if not path.exists():
        return deepcopy(DEFAULT_CONFIG)

    text = path.read_text(encoding="utf-8")
    loaded = json.loads(strip_json_comments(text))

    if not isinstance(loaded,dict):
        raise ValueError(f"配置文件必须是 JSON object: {path}")

    return deep_merge(DEFAULT_CONFIG,loaded)


def load_config(path: str | Path | None = None) -> dict[str,Any]:
    path = config_path(path)
    return deepcopy(_load_config_cached(str(path)))


def clear_config_cache():
    _load_config_cached.cache_clear()


def section(name: str,path: str | Path | None = None) -> dict[str,Any]:
    value = load_config(path).get(name,{})
    if not isinstance(value,dict):
        raise ValueError(f"配置 section 必须是 object: {name}")
    return value


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT_DIR / path
