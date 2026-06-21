from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    category: str
    content: str

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "content": self.content,
        }
