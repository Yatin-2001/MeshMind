"""Skill ABC, SKILL.md contract models, and structured SkillResult types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from core.fs_acl import WriteAccessGate
    from profiles.base import ProfileConfig


@dataclass(frozen=True)
class SkillContract:
    """Parsed metadata and instructions from a skill folder's SKILL.md."""

    name: str
    summary: str
    input_format: str
    when_to_use: str
    when_not_to_use: str
    edge_cost_and_limits: str
    known_failure_modes: str
    sections: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProposedSkillAction:
    """State-changing action proposed by a skill during read-only planning/gathering."""

    action_id: str
    skill: str
    label: str
    payload: dict[str, Any]
    requires_explicit_approval: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "type": f"skill:{self.skill}",
            "skill": self.skill,
            "label": self.label,
            "requires_explicit_approval": self.requires_explicit_approval,
            "payload": self.payload,
        }


@dataclass(frozen=True)
class SkillResult:
    """Structured return value from running a skill's read phase."""

    skill_name: str
    status: Literal["ok", "error"]
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    simulated: bool = False
    proposed_actions: list[ProposedSkillAction] = field(default_factory=list)

    @property
    def proposed_action(self) -> dict[str, Any] | None:
        return self.proposed_actions[0].to_dict() if self.proposed_actions else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "status": self.status,
            "summary": self.summary,
            "data": self.data,
            "simulated": self.simulated,
            "proposed_actions": [a.to_dict() for a in self.proposed_actions],
            "proposed_action": self.proposed_action,
        }


class BaseSkill(ABC):
    """Abstract base class for runtime-discovered MeshMind folder skills."""

    name: str = ""
    mode: Literal["read_only", "approval_gated_write"] = "read_only"
    contract: SkillContract | None = None

    @abstractmethod
    def execute_read(
        self,
        query: str,
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
    ) -> SkillResult:
        """Execute the read/validation phase. Must NEVER perform persistent writes."""
        raise NotImplementedError

    def execute_approved_action(
        self,
        action: dict[str, Any],
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
        thread_id: str = "default",
    ) -> dict[str, Any]:
        """Execute an explicitly approved write action inside action_agent."""
        return {"type": f"skill:{self.name}", "status": "noop", "detail": "Read-only skill"}
