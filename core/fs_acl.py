"""Centralized Write-Access Control Gate enforcing actor-scoped filesystem isolation."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from profiles.base import ProfileConfig

logger = logging.getLogger("meshmind.acl")


class WriteAccessDeniedError(PermissionError):
    """Raised when an actor attempts to write outside its allowed directory roots."""


@dataclass
class WriteAccessGate:
    """Centralized filesystem write gate for all actions, KB uploads, logs, and skills."""

    output_dir: Path
    kb_dir: Path
    data_dir: Path
    extra_run_dir: Path | None = None
    audit_log: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_profile(cls, profile: "ProfileConfig") -> "WriteAccessGate":
        return cls(
            output_dir=profile.output_dir,
            kb_dir=profile.kb_dir,
            data_dir=profile.data_dir,
            extra_run_dir=profile.run_dir,
        )

    def _allowed_roots_for(self, actor: str) -> list[Path]:
        if actor == "action_executor":
            roots = [self.output_dir / "vault", self.output_dir / "actions"]
            if self.extra_run_dir is not None:
                roots.append(self.extra_run_dir)
            return roots
        if actor == "kb_ingestor":
            return [self.kb_dir]
        if actor == "telemetry_logger":
            return [self.output_dir]
        if actor.startswith("skill:"):
            skill_name = actor.split(":", 1)[1].strip()
            if not skill_name or not re.fullmatch(r"[a-zA-Z0-9_-]+", skill_name):
                return []
            return [self.data_dir / "skills" / skill_name]
        return []

    def _deny(self, actor: str, target_path: Path, allowed_roots: list[Path], reason: str) -> None:
        entry = {
            "event": "ACL_WRITE_DENIED",
            "actor": actor,
            "attempted_path": str(target_path),
            "allowed_roots": [str(r.resolve()) for r in allowed_roots],
            "reason": reason,
            "timestamp_ms": int(time.time() * 1000),
        }
        self.audit_log.append(entry)
        logger.warning(
            "ACL_WRITE_DENIED actor=%s attempted_path=%s allowed_roots=%s reason=%s",
            actor,
            target_path,
            entry["allowed_roots"],
            reason,
        )
        raise WriteAccessDeniedError(
            f"Write access denied for actor '{actor}' to '{target_path}' ({reason})."
        )

    def assert_write_allowed(self, actor: str, target_path: Path | str) -> Path:
        """Verify target_path resides strictly inside actor's allowlisted roots."""
        raw = Path(target_path)
        allowed_roots = self._allowed_roots_for(actor)
        if not allowed_roots:
            self._deny(actor, raw, allowed_roots, "unknown or unauthorized actor")

        if ".." in raw.parts:
            self._deny(actor, raw, allowed_roots, "path traversal '..' rejected")

        resolved_roots = [r.resolve() for r in allowed_roots]
        resolved_target = raw.resolve()

        if not any(resolved_target.is_relative_to(root) for root in resolved_roots):
            self._deny(actor, raw, allowed_roots, "outside actor allowlist")

        return resolved_target

    def write_text(
        self, actor: str, path: Path | str, content: str, encoding: str = "utf-8"
    ) -> Path:
        resolved = self.assert_write_allowed(actor, path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(content, encoding=encoding)
        return resolved

    def write_bytes(self, actor: str, path: Path | str, data: bytes) -> Path:
        resolved = self.assert_write_allowed(actor, path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_bytes(data)
        return resolved

    def append_text(
        self, actor: str, path: Path | str, content: str, encoding: str = "utf-8"
    ) -> Path:
        resolved = self.assert_write_allowed(actor, path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with resolved.open("a", encoding=encoding) as fh:
            fh.write(content)
        return resolved

    def delete_file(self, actor: str, path: Path | str) -> bool:
        resolved = self.assert_write_allowed(actor, path)
        if resolved.is_file():
            resolved.unlink()
            return True
        return False
