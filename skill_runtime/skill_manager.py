import glob
import os
import re
from pathlib import Path

from skill_runtime.skill import Skill


COMMON_MISTAKES_CATEGORY = "common_mistakes"
GENERAL_CATEGORY = "general"


class SkillManager:
    def __init__(self,skills_dir: str | Path,enabled: bool = True):
        self.enabled = enabled
        self._skills_dir = Path(skills_dir).expanduser()
        self.generation = self._read_generation()
        self.general_skills: list[Skill] = []
        self.task_specific_skills: dict[str,list[Skill]] = {}
        self.common_mistakes: list[Skill] = []
        self._skill_names: set[str] = set()
        if self.enabled:
            self.load()

    def load(self):
        self.general_skills.clear()
        self.task_specific_skills.clear()
        self.common_mistakes.clear()
        self._skill_names.clear()
        pattern = os.path.join(str(self._skills_dir),"*","SKILL.md")
        for path in sorted(glob.glob(pattern)):
            try:
                skill = parse_skill_file(Path(path))
            except Exception as exc:
                print(f"[OpenClaw] skill load failed path={path} reason={exc}",flush=True)
                continue
            self._add_to_memory(skill)

    def snapshot(self) -> dict:
        return {
            "generation": self.generation,
            "general_skills": [skill.to_dict() for skill in self.general_skills],
            "task_specific_skills": {
                category: [skill.to_dict() for skill in skills]
                for category,skills in self.task_specific_skills.items()
            },
            "common_mistakes": [skill.to_dict() for skill in self.common_mistakes],
        }

    def retrieve(self,task_desc: str,top_k: int = 3) -> list[Skill]:
        if not self.enabled:
            return []

        selected = []
        selected.extend(self.general_skills[:top_k])
        selected.extend(self.common_mistakes[:top_k])
        return dedupe_skills(selected)[:max(top_k * 3,top_k)]

    def all_skills(self) -> list[Skill]:
        selected = []
        selected.extend(self.general_skills)
        for skills in self.task_specific_skills.values():
            selected.extend(skills)
        selected.extend(self.common_mistakes)
        return dedupe_skills(selected)

    def skill_metadata(self) -> list[dict]:
        return [
            {
                "name": skill.name,
                "description": skill.description,
                "category": skill.category,
            }
            for skill in self.all_skills()
        ]

    def skills_by_names(self,names: list[str],top_k: int | None = None) -> list[Skill]:
        wanted = []
        seen = set()
        for name in names:
            safe = safe_name(str(name))
            if not safe or safe in seen:
                continue
            wanted.append(safe)
            seen.add(safe)

        by_name = {skill.name: skill for skill in self.all_skills()}
        selected = [by_name[name] for name in wanted if name in by_name]
        return selected[:top_k] if top_k is not None else selected

    def format_active_skills(self,skills: list[Skill]) -> str:
        if not skills:
            return ""

        parts = ["## Active Skills"]
        for skill in skills:
            parts.extend([
                "",
                f"### {skill.name}",
                f"_{skill.description}_",
                "",
                skill.content.strip(),
            ])
        return "\n".join(parts).strip()

    def format_for_conversation(self,skills: list[Skill]) -> str:
        return self.format_active_skills(skills)

    def add_skills(self,skills: list[Skill] | list[dict]) -> list[Skill]:
        added = []
        for item in skills:
            skill = item if isinstance(item,Skill) else skill_from_dict(item)
            validate_skill(skill)
            if skill.name in self._skill_names:
                continue
            self._write_skill(skill)
            self._add_to_memory(skill)
            added.append(skill)

        if added:
            self.generation += 1
            self._write_generation()
        return added

    def _add_to_memory(self,skill: Skill):
        if skill.name in self._skill_names:
            return
        self._skill_names.add(skill.name)
        if skill.category == COMMON_MISTAKES_CATEGORY:
            self.common_mistakes.append(skill)
        elif skill.category == GENERAL_CATEGORY:
            self.general_skills.append(skill)
        else:
            self.task_specific_skills.setdefault(skill.category,[]).append(skill)

    def _write_skill(self,skill: Skill):
        path = self._skills_dir / safe_name(skill.name) / "SKILL.md"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(format_skill_file(skill),encoding="utf-8")

    def _generation_path(self) -> Path:
        return self._skills_dir / ".generation"

    def _read_generation(self) -> int:
        path = self._generation_path()
        if not path.exists():
            return 0
        try:
            return max(0,int(path.read_text(encoding="utf-8").strip() or "0"))
        except (OSError,ValueError):
            return 0

    def _write_generation(self):
        self._skills_dir.mkdir(parents=True,exist_ok=True)
        self._generation_path().write_text(f"{self.generation}\n",encoding="utf-8")


def parse_skill_file(path: Path) -> Skill:
    text = path.read_text(encoding="utf-8")
    metadata,content = parse_front_matter(text)
    skill = Skill(
        name=str(metadata.get("name") or path.parent.name).strip(),
        description=str(metadata.get("description") or "").strip(),
        category=str(metadata.get("category") or GENERAL_CATEGORY).strip(),
        content=content.strip(),
    )
    validate_skill(skill)
    return skill


def parse_front_matter(text: str) -> tuple[dict,str]:
    if not text.startswith("---"):
        return {},text

    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$",text,flags=re.S)
    if not match:
        return {},text

    metadata = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key,value = line.split(":",1)
        metadata[key.strip()] = value.strip().strip('"').strip("'")
    return metadata,match.group(2)


def format_skill_file(skill: Skill) -> str:
    return (
        "---\n"
        f"name: {skill.name}\n"
        f"description: {skill.description}\n"
        f"category: {skill.category}\n"
        "---\n\n"
        f"{skill.content.strip()}\n"
    )


def skill_from_dict(item: dict) -> Skill:
    return Skill(
        name=safe_name(str(item.get("name","")).strip()),
        description=str(item.get("description","")).strip(),
        category=str(item.get("category",GENERAL_CATEGORY)).strip() or GENERAL_CATEGORY,
        content=str(item.get("content","")).strip(),
    )


def validate_skill(skill: Skill):
    if not skill.name:
        raise ValueError("skill name is required")
    if safe_name(skill.name) != skill.name:
        raise ValueError(f"skill name must be a safe slug: {skill.name}")
    if not skill.description:
        raise ValueError(f"skill description is required: {skill.name}")
    if not skill.content:
        raise ValueError(f"skill content is required: {skill.name}")


def safe_name(value: str) -> str:
    name = value.strip().lower()
    name = re.sub(r"[^a-z0-9._-]+","-",name)
    name = name.strip("-._")
    return name


def dedupe_skills(skills: list[Skill]) -> list[Skill]:
    seen = set()
    output = []
    for skill in skills:
        if skill.name in seen:
            continue
        seen.add(skill.name)
        output.append(skill)
    return output
