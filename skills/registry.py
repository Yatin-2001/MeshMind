"""Runtime folder-based skill discovery, SKILL.md contract parser, and catalog renderer."""

from __future__ import annotations

import importlib.util
import inspect
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from skills.base import BaseSkill, SkillContract, SkillResult

if TYPE_CHECKING:
    from core.fs_acl import WriteAccessGate
    from profiles.base import ProfileConfig


class DuplicateSkillError(ValueError):
    """Raised when two skill plugins declare the same skill name."""


class InvalidSkillContractError(ValueError):
    """Raised when a skill folder is missing SKILL.md or required contract sections."""


REQUIRED_SECTIONS = (
    "Summary",
    "Input Format",
    "When to Use",
    "When Not to Use",
    "Edge Cost & Limits",
    "Known Failure Modes",
)


def parse_skill_markdown(md_path: Path) -> SkillContract:
    """Parse and validate a skill folder's SKILL.md file."""
    if not md_path.is_file():
        raise InvalidSkillContractError(f"Missing SKILL.md at {md_path}")

    raw = md_path.read_text(encoding="utf-8")
    header_match = re.search(r"^#\s+([a-zA-Z0-9_-]+)\s*$", raw, flags=re.MULTILINE)
    if not header_match:
        raise InvalidSkillContractError(f"{md_path} must start with '# <skill_name>'")
    skill_name = header_match.group(1).strip()

    sections: dict[str, str] = {}
    current_heading: str | None = None
    buf: list[str] = []

    for line in raw.splitlines():
        sec_match = re.match(r"^##\s+(.+?)\s*$", line)
        if sec_match:
            if current_heading is not None:
                sections[current_heading] = "\n".join(buf).strip()
            current_heading = sec_match.group(1).strip()
            buf = []
        elif current_heading is not None:
            buf.append(line)

    if current_heading is not None:
        sections[current_heading] = "\n".join(buf).strip()

    missing = [s for s in REQUIRED_SECTIONS if not sections.get(s)]
    if missing:
        raise InvalidSkillContractError(
            f"{md_path} is missing required SKILL.md sections: {missing}"
        )

    return SkillContract(
        name=skill_name,
        summary=sections["Summary"].splitlines()[0].strip(),
        input_format=sections["Input Format"],
        when_to_use=sections["When to Use"],
        when_not_to_use=sections["When Not to Use"],
        edge_cost_and_limits=sections["Edge Cost & Limits"],
        known_failure_modes=sections["Known Failure Modes"],
        sections=sections,
    )


class SkillRegistry:
    """Runtime-discovered registry of folder-based BaseSkill plugins."""

    def __init__(self) -> None:
        self._skills: dict[str, BaseSkill] = {}

    def register(self, skill: BaseSkill) -> None:
        """Register a skill instance, refusing empty or duplicate names outright."""
        if not skill.name or not skill.name.strip():
            raise ValueError(f"Skill {skill.__class__.__name__} must define a non-empty `name`.")
        if skill.name in self._skills:
            raise DuplicateSkillError(f"Duplicate skill name detected: '{skill.name}'")
        self._skills[skill.name] = skill

    def discover(self, skills_root: Path | None = None) -> "SkillRegistry":
        """Scan skills/*/ folders at runtime, validate SKILL.md contracts, and load skill.py."""
        root = skills_root or Path(__file__).resolve().parent
        if not root.is_dir():
            return self

        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith(("__", ".")):
                continue
            skill_md = entry / "SKILL.md"
            skill_py = entry / "skill.py"
            if not skill_md.exists() and not skill_py.exists():
                continue

            contract = parse_skill_markdown(skill_md)
            if contract.name != entry.name:
                raise InvalidSkillContractError(
                    f"SKILL.md header '# {contract.name}' does not match folder name '{entry.name}'."
                )
            if not skill_py.is_file():
                raise InvalidSkillContractError(f"Missing skill.py in {entry}")

            mod_name = f"meshmind_skill_plugin_{entry.name}"
            spec = importlib.util.spec_from_file_location(mod_name, str(skill_py))
            if spec is None or spec.loader is None:
                raise InvalidSkillContractError(f"Unable to load module spec from {skill_py}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            skill_cls = None
            for _, obj in inspect.getmembers(module, inspect.isclass):
                if issubclass(obj, BaseSkill) and obj is not BaseSkill and obj.__module__ == mod_name:
                    skill_cls = obj
                    break

            if skill_cls is None:
                raise InvalidSkillContractError(
                    f"{skill_py} must define a concrete BaseSkill subclass."
                )

            instance = skill_cls()
            if instance.name != entry.name:
                raise InvalidSkillContractError(
                    f"Skill class name '{instance.name}' does not match folder '{entry.name}'."
                )
            instance.contract = contract
            self.register(instance)

        return self

    def get(self, name: str) -> BaseSkill | None:
        return self._skills.get(name)

    def list_names(self) -> list[str]:
        return list(self._skills.keys())

    def list_skills(self) -> list[BaseSkill]:
        return list(self._skills.values())

    def render_catalog(self, mode: Literal["terse", "full"] = "full") -> str:
        """Render skill catalog in 'terse' (Edge) or 'full' (Cloud) format."""
        if not self._skills:
            return "No optional skills registered."

        lines: list[str] = []
        for skill in self._skills.values():
            c = skill.contract
            if mode == "terse":
                summary = c.summary if c else skill.name
                fmt = c.input_format.splitlines()[0] if c else "text"
                lines.append(f"- {skill.name}: {summary} | input: {fmt}")
            else:
                if c:
                    lines.append(
                        f"- **{skill.name}** ({skill.mode}): {c.summary}\n"
                        f"  - Input Format: {c.input_format}\n"
                        f"  - When to Use: {c.when_to_use}\n"
                        f"  - When Not to Use: {c.when_not_to_use}\n"
                        f"  - Edge Cost & Limits: {c.edge_cost_and_limits}"
                    )
                else:
                    lines.append(f"- **{skill.name}** ({skill.mode})")
        return "\n".join(lines)

    def load_contract_sections(
        self, skill_name: str, sections: list[str] | None = None
    ) -> str:
        """Load specific SKILL.md contract sections on demand after planner selection."""
        skill = self.get(skill_name)
        if skill is None or skill.contract is None:
            return ""
        target_keys = sections or list(skill.contract.sections.keys())
        out: list[str] = []
        for key in target_keys:
            body = skill.contract.sections.get(key)
            if body:
                out.append(f"## {key}\n{body}")
        return "\n\n".join(out)

    def run_skill(
        self,
        skill_name: str,
        skill_input: str,
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
    ) -> SkillResult:
        skill = self.get(skill_name)
        if skill is None:
            return SkillResult(
                skill_name=skill_name,
                status="error",
                summary=f"Unknown skill '{skill_name}'. Available: {self.list_names()}",
            )
        try:
            return skill.execute_read(skill_input, acl_gate=acl_gate, profile=profile)
        except Exception as exc:
            return SkillResult(
                skill_name=skill_name,
                status="error",
                summary=f"Skill '{skill_name}' raised an error: {exc}",
            )

    def execute_approved_action(
        self,
        action: dict[str, Any],
        *,
        acl_gate: "WriteAccessGate",
        profile: "ProfileConfig",
        thread_id: str = "default",
    ) -> dict[str, Any]:
        skill_name = str(
            action.get("skill") or str(action.get("type", "")).removeprefix("skill:")
        )
        skill = self.get(skill_name)
        if skill is None:
            return {
                "type": f"skill:{skill_name}",
                "status": "error",
                "detail": f"Skill '{skill_name}' not found in registry.",
            }
        return skill.execute_approved_action(
            action,
            acl_gate=acl_gate,
            profile=profile,
            thread_id=thread_id,
        )
