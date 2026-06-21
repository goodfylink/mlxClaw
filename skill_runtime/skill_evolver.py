import json
import re

from skill_runtime.skill_manager import GENERAL_CATEGORY, SkillManager, safe_name, skill_from_dict


EVOLVER_SYSTEM_PROMPT = """
你是 SkillEvolver。根据失败会话提炼可复用 skill。
只输出 JSON 数组，每个元素包含：
name, description, content, category
要求：
- name 必须是英文 slug，只能包含小写字母、数字、点、下划线、连字符。
- description 必须说明何时使用这个 skill。
- content 必须是可执行的 Markdown 操作规则，包含反模式或注意事项。
- 不要重复 existing_skill_names 中已经存在的 skill。
"""

DEFAULT_CATEGORIES = ["general","coding","research","security","data","common_mistakes"]
MAX_FAILURE_CONTEXT_CHARS = 6000


def build_evolver_prompt(
        failure_context: str,
        existing_skill_names: list[str],
        categories: list[str],
) -> str:
    return json.dumps(
        {
            "failure_context": failure_context,
            "existing_skill_names": existing_skill_names,
            "available_categories": categories,
            "instruction": (
                "从失败模式中生成少量可复用、非重复的 skill。"
                "只返回 JSON 数组，不要 markdown fence，不要解释。"
            ),
        },
        ensure_ascii=False,
        indent=2,
    )


def strip_code_fence(text: str) -> str:
    text = text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$",text,flags=re.S | re.I)
    return match.group(1).strip() if match else text


def parse_evolver_output(text: str) -> list[dict]:
    if not isinstance(text,str):
        return []

    text = strip_code_fence(text)
    try:
        data = json.loads(text)
    except Exception:
        match = re.search(r"\[.*\]",text,flags=re.S)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
        except Exception:
            return []

    if not isinstance(data,list):
        return []
    return [item for item in data if isinstance(item,dict)]


def failure_sample_to_text(sample: dict) -> str:
    prompt = (
        sample.get("prompt_text")
        or sample.get("user_message")
        or sample.get("prompt")
        or ""
    )
    response = (
        sample.get("response_text")
        or sample.get("assistant_response")
        or sample.get("response")
        or ""
    )
    reward = sample.get("reward",0.0)
    reason = sample.get("judge_reason") or sample.get("reason") or ""
    active_skills = sample.get("active_skill_names") or []
    if isinstance(active_skills,list):
        active_skills_text = ", ".join(str(name) for name in active_skills)
    else:
        active_skills_text = str(active_skills)

    parts = [
        f"reward: {reward}",
        f"prompt_text:\n{str(prompt).strip()}",
        f"response_text:\n{str(response).strip()}",
    ]
    if reason:
        parts.append(f"judge_reason:\n{str(reason).strip()}")
    if active_skills_text:
        parts.append(f"active_skill_names: {active_skills_text}")
    return "\n\n".join(parts)


def build_failure_context(samples: list[dict],max_chars: int = MAX_FAILURE_CONTEXT_CHARS) -> str:
    chunks = []
    used = 0
    for index,sample in enumerate(samples,1):
        chunk = f"### failure_sample_{index}\n{failure_sample_to_text(sample)}"
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunk = chunk[:remaining].rstrip()
        chunks.append(chunk)
        used += len(chunk)
    return "\n\n".join(chunks)


def normalize_proposals(
        proposals: list[dict],
        existing_skill_names: list[str],
        categories: list[str],
        max_new_skills: int,
) -> list[dict]:
    normalized = []
    seen = set(existing_skill_names)
    category_set = set(categories)
    dyn_index = 1

    for item in proposals:
        if len(normalized) >= max_new_skills:
            break

        description = str(item.get("description","")).strip()
        content = str(item.get("content","")).strip()
        if not description or not content:
            continue

        raw_name = str(item.get("name","")).strip()
        name = safe_name(raw_name)
        if not name or name in seen:
            while True:
                candidate = f"dyn-{dyn_index:03d}"
                dyn_index += 1
                if candidate not in seen:
                    name = candidate
                    break

        category = str(item.get("category",GENERAL_CATEGORY)).strip() or GENERAL_CATEGORY
        if category not in category_set:
            category = GENERAL_CATEGORY

        normalized.append({
            "name": name,
            "description": description,
            "content": content,
            "category": category,
        })
        seen.add(name)

    return normalized


class SkillEvolver:
    def __init__(self,skill_manager: SkillManager,llm_client=None):
        self.skill_manager = skill_manager
        self.llm_client = llm_client

    def existing_skill_names(self) -> list[str]:
        snapshot = self.skill_manager.snapshot()
        names = [skill["name"] for skill in snapshot["general_skills"]]
        for skills in snapshot["task_specific_skills"].values():
            names.extend(skill["name"] for skill in skills)
        names.extend(skill["name"] for skill in snapshot["common_mistakes"])
        return sorted(set(names))

    def propose_from_text(
            self,
            failure_context: str,
            categories: list[str] | None = None,
            max_new_skills: int = 3,
    ) -> list[dict]:
        if self.llm_client is None:
            return []

        categories = categories or DEFAULT_CATEGORIES
        prompt = build_evolver_prompt(
            failure_context=failure_context,
            existing_skill_names=self.existing_skill_names(),
            categories=categories,
        )
        raw = self.llm_client.chat(
            system_prompt=EVOLVER_SYSTEM_PROMPT,
            user_prompt=prompt,
            temperature=0.2,
        )
        return normalize_proposals(
            parse_evolver_output(raw),
            existing_skill_names=self.existing_skill_names(),
            categories=categories,
            max_new_skills=max_new_skills,
        )

    def propose_from_samples(
            self,
            failure_samples: list[dict],
            categories: list[str] | None = None,
            max_new_skills: int = 3,
    ) -> list[dict]:
        if not failure_samples:
            return []
        return self.propose_from_text(
            build_failure_context(failure_samples),
            categories=categories,
            max_new_skills=max_new_skills,
        )

    def add_proposals(self,proposals: list[dict]):
        skills = [skill_from_dict(item) for item in proposals]
        return self.skill_manager.add_skills(skills)

    def evolve_from_samples(
            self,
            failure_samples: list[dict],
            categories: list[str] | None = None,
            max_new_skills: int = 3,
    ):
        proposals = self.propose_from_samples(
            failure_samples,
            categories=categories,
            max_new_skills=max_new_skills,
        )
        return self.add_proposals(proposals)
