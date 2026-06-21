import json
import re
from dataclasses import dataclass

from policy.generate_with_logprobs import clean_text, generate_with_logprobs
from proxy.turn_type import is_training_turn


DECISION_SYSTEM_PROMPT = """
你是检索决策器。判断用户问题是否需要外部资料才能可靠回答。

需要搜索的情况：
- 涉及最新信息、版本、价格、新闻、接口变化
- 涉及具体库、框架、工具、报错、文档
- 本地模型可能不可靠的事实性问题
- 用户显式要求查资料、搜索、验证、最新

不需要搜索的情况：
- 普通闲聊
- 纯写作、改写、总结用户已给内容
- 简单数学或常识
- 用户明确要求不要联网

只输出 JSON：
{
  "should_search": true,
  "query": "搜索查询",
  "reason": "简短原因"
}
"""


@dataclass(frozen=True)
class SearchDecision:
    should_search: bool
    query: str
    reason: str
    user_message: str
    forced: bool = False
    disabled: bool = False


def parse_search_decision(text: str,default_when_uncertain: bool = False) -> dict:
    if not isinstance(text,str):
        return {
            "should_search": False,
            "query": "",
            "reason": "search decision parse failed",
        }

    try:
        data = json.loads(text.strip())
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return {
                "should_search": False,
                "query": "",
                "reason": "search decision parse failed",
            }
        try:
            data = json.loads(match.group(0))
        except Exception:
            return {
                "should_search": False,
                "query": "",
                "reason": "search decision parse failed",
            }

    if not isinstance(data,dict):
        return {
            "should_search": False,
            "query": "",
            "reason": "search decision parse failed",
        }

    reason = str(data.get("reason","")).strip()
    uncertain = "不确定" in reason or "uncertain" in reason.lower()
    should_search = bool(data.get("should_search",False))
    if uncertain and default_when_uncertain:
        should_search = True

    query = str(data.get("query","")).strip()
    if should_search and not query:
        should_search = False
        reason = reason or "search query empty"

    return {
        "should_search": should_search,
        "query": clean_text(query),
        "reason": clean_text(reason or "model decision"),
    }


def strip_search_prefix(user_message: str,retrieval_config: dict) -> tuple[str,str | None]:
    force_prefix = str(retrieval_config.get("force_search_prefix","/search "))
    disable_prefix = str(retrieval_config.get("disable_search_prefix","/no-search "))

    if user_message.startswith(disable_prefix):
        return user_message[len(disable_prefix):].strip(),"disable"
    if user_message.startswith(force_prefix):
        return user_message[len(force_prefix):].strip(),"force"
    return user_message,None


def build_decision_prompt(tokenizer,user_message: str) -> str:
    messages = [
        {"role": "system", "content": DECISION_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if isinstance(prompt,str):
        return clean_text(prompt)
    return clean_text(str(prompt))


def decide_need_search(
        user_message: str,
        turn_type: str,
        retrieval_config: dict,
        model=None,
        tokenizer=None,
) -> SearchDecision:
    cleaned_message,prefix_action = strip_search_prefix(user_message,retrieval_config)
    cleaned_message = cleaned_message or user_message

    if prefix_action == "disable":
        return SearchDecision(
            should_search=False,
            query="",
            reason="user disabled search",
            user_message=cleaned_message,
            disabled=True,
        )

    if not bool(retrieval_config.get("enabled",False)):
        return SearchDecision(
            should_search=False,
            query="",
            reason="retrieval disabled",
            user_message=cleaned_message,
        )

    if not is_training_turn(turn_type):
        return SearchDecision(
            should_search=False,
            query="",
            reason="non-main turn",
            user_message=cleaned_message,
        )

    if prefix_action == "force":
        return SearchDecision(
            should_search=True,
            query=cleaned_message,
            reason="user forced search",
            user_message=cleaned_message,
            forced=True,
        )

    if str(retrieval_config.get("decision_mode","model")) != "model":
        return SearchDecision(
            should_search=False,
            query="",
            reason="decision mode disabled",
            user_message=cleaned_message,
        )

    if model is None or tokenizer is None:
        return SearchDecision(
            should_search=False,
            query="",
            reason="search decision model unavailable",
            user_message=cleaned_message,
        )

    try:
        prompt = build_decision_prompt(tokenizer,cleaned_message)
        result = generate_with_logprobs(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt,
            max_new_tokens=int(retrieval_config.get("decision_max_tokens",96)),
            temperature=float(retrieval_config.get("decision_temperature",0.0)),
        )
        parsed = parse_search_decision(
            result["response"],
            default_when_uncertain=bool(
                retrieval_config.get("default_when_uncertain",False)
            ),
        )
    except Exception as exc:
        parsed = {
            "should_search": False,
            "query": "",
            "reason": f"search decision failed: {exc}",
        }

    return SearchDecision(
        should_search=bool(parsed["should_search"]),
        query=str(parsed["query"]),
        reason=str(parsed["reason"]),
        user_message=cleaned_message,
    )
