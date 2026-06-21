import json
import math
import re

JUDGE_SYSTEM_PROMPT = """
你是一个严格的对话质量评审员。

你会看到：
1. 上一轮用户问题
2. assistant 的回复
3. 用户下一轮消息

请根据用户下一轮反应，判断 assistant 上一轮回复是否有帮助。

评分规则：
1：用户下一轮表现出问题解决、理解、继续推进、接受建议
0：无法判断、用户换话题、反馈不明确
-1：用户下一轮表示仍然报错、没懂、否定、纠正 assistant、问题未解决

label 只能是：
success, continue, confused, failed, correction, new_topic, neutral

只输出 JSON：
{
  "label": "success",
  "reward": 1,
  "confidence": 0.9,
  "reason": "用户表示已经解决并继续推进"
}
"""

ALLOWED_LABELS = {
    "success",
    "continue",
    "confused",
    "failed",
    "correction",
    "new_topic",
    "neutral",
}

LABEL_REWARD = {
    "success": 1,
    "continue": 1,
    "confused": 0,
    "failed": -1,
    "correction": -1,
    "new_topic": 0,
    "neutral": 0,
}

PARSE_FAILED = {
    "label": "neutral",
    "reward": 0,
    "confidence": 0.0,
    "reason": "Judge output parse failed",
}

def build_judge_prompt(
        prev_user_message: str,
        assistant_response: str,
        next_user_message: str,
) -> str:
    return f"""
    上一轮用户问题：
    {prev_user_message}

    assistant 回复：
    {assistant_response}

    用户下一轮消息：
    {next_user_message}

    请判断 assistant 上一轮回复质量。
    """

def parse_judge_output(text: str) -> dict:
    if not isinstance(text,str):
        return dict(PARSE_FAILED)

    text = text.strip()
    try:
        data = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return dict(PARSE_FAILED)
        try:
            data = json.loads(match.group(0))
        except Exception:
            return dict(PARSE_FAILED)

    if not isinstance(data,dict):
        return dict(PARSE_FAILED)

    label = data.get("label","neutral")
    if label not in ALLOWED_LABELS:
        label = "neutral"

    try:
        reward = int(data.get("reward",LABEL_REWARD[label]))
    except (TypeError,ValueError,OverflowError):
        reward = LABEL_REWARD[label]

    reason = str(data.get("reason",""))

    if reward not in [1,0,-1]:
        reward = LABEL_REWARD[label]

    try:
        confidence = float(data.get("confidence",0.0))
    except (TypeError,ValueError,OverflowError):
        confidence = 0.0
    if not math.isfinite(confidence):
        confidence = 0.0


    return {
        "label": label,
        "reward": reward,
        "confidence": confidence,
        "reason": reason,
    }
