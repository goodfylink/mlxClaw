import json
import re

from policy.generate_with_logprobs import clean_text, generate_with_logprobs
from skill_runtime.skill_manager import SkillManager


SKILL_SELECTOR_SYSTEM_PROMPT = """
You are SkillSelector.
Choose which skills should be active for the next assistant response.
Return only a JSON array of skill names, for example:
["search-effectively", "use-evidence-carefully"]
Return [] when no skill is useful.
"""


def build_skill_selector_prompt(
        task_desc: str,
        skill_metadata: list[dict],
        top_k: int,
) -> str:
    return json.dumps(
        {
            "task": task_desc,
            "max_skills": top_k,
            "available_skills": skill_metadata,
            "instruction": (
                "Select only skills that directly improve the next response. "
                "Use each skill's description and category to decide. "
                "Do not invent names. Return only a JSON array of names."
            ),
        },
        ensure_ascii=False,
        indent=2,
    )


def parse_skill_selection(text: str) -> list[str]:
    if not isinstance(text,str):
        return []

    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$",text,flags=re.S | re.I)
    if fence:
        text = fence.group(1).strip()

    try:
        data = json.loads(text)
    except Exception:
        match = re.search(r"\[.*?\]",text,flags=re.S)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except Exception:
            return []

    if isinstance(data,list):
        return [str(item).strip() for item in data if str(item).strip()]

    if isinstance(data,dict) and isinstance(data.get("skills"),list):
        return [
            str(item).strip()
            for item in data["skills"]
            if str(item).strip()
        ]

    return []


class SkillSelector:
    def __init__(self,skill_manager: SkillManager):
        self.skill_manager = skill_manager

    def select(
            self,
            model,
            tokenizer,
            task_desc: str,
            top_k: int = 3,
            max_new_tokens: int = 96,
            temperature: float = 0.0,
    ):
        metadata = self.skill_manager.skill_metadata()
        if not metadata:
            return []

        messages = [
            {
                "role": "system",
                "content": clean_text(SKILL_SELECTOR_SYSTEM_PROMPT),
            },
            {
                "role": "user",
                "content": clean_text(
                    build_skill_selector_prompt(
                        task_desc=task_desc,
                        skill_metadata=metadata,
                        top_k=top_k,
                    )
                ),
            },
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        result = generate_with_logprobs(
            model=model,
            tokenizer=tokenizer,
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        selected_names = parse_skill_selection(result["response"])
        return self.skill_manager.skills_by_names(selected_names,top_k=top_k)
