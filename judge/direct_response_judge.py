import json
import math
import re

DIRECT_JUDGE_SYSTEM_PROMPT = """
你是一个严格的 AI 回答质量评审员。

你会看到：
1. 用户问题
2. assistant 回答

请判断 assistant 回答是否准确、是否完成问题、是否有明显错误。

评分规则：
1：回答准确，基本完成问题
0：部分正确，但不完整、不够清楚，或无法判断
-1：明显错误、跑题、胡说、没有完成核心问题

只输出 JSON：
{
  "reward": 1,
  "confidence": 0.9,
  "reason": "回答准确"
}
"""

def build_direct_judge_prompt(question: str,answer: str) -> str:
    return f"""
    用户问题：
    {question}

    assistant 回答：
    {answer}

    请给这个回答打分。
    """

def parse_direct_judge_output(text: str) -> dict[str, int | float | str] | None:
    if not isinstance(text,str):
        return {
            "reward": 0,
            "confidence": 0.0,
            "reason": "Judge output parse failed",
        }

    text = text.strip()

    try:
        data = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return {
                "reward": 0,
                "confidence": 0.0,
                "reason": "Judge output parse failed",
            }
        try:
            data = json.loads(match.group(0))
        except Exception:
            return {
                "reward": 0,
                "confidence": 0.0,
                "reason": "Judge output parse failed",
            }
    if not isinstance(data,dict):
        return {
            "reward": 0,
            "confidence": 0.0,
            "reason": "Judge output parse failed",
        }

    try:
        reward = int(data.get("reward", 0))
    except (TypeError,ValueError,OverflowError):
        reward = 0
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError,ValueError,OverflowError):
        confidence = 0.0
    if not math.isfinite(confidence):
        confidence = 0.0
    reason = str(data.get("reason", ""))

    if reward not in [-1,0,1]:
        reward = 0
    return {
        "reward": reward,
        "confidence": confidence,
        "reason": reason,
    }
