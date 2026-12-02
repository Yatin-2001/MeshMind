"""Runtime-discovered Skill Plugins for MeshMind."""

from pathlib import Path

from skills.base import BaseSkill, ProposedSkillAction, SkillContract, SkillResult
from skills.registry import (
    DuplicateSkillError,
    InvalidSkillContractError,
    SkillRegistry,
    parse_skill_markdown,
)


def get_default_skill_registry(skills_root: Path | None = None) -> SkillRegistry:
    """Discover and return all folder-based skills under skills/."""
    return SkillRegistry().discover(skills_root=skills_root)


__all__ = [
    "BaseSkill",
    "ProposedSkillAction",
    "SkillContract",
    "SkillResult",
    "DuplicateSkillError",
    "InvalidSkillContractError",
    "SkillRegistry",
    "parse_skill_markdown",
    "get_default_skill_registry",
]
