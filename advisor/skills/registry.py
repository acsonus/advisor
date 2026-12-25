"""Skill discovery and YAML frontmatter registry for advisor/.agents/skills."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - fallback when PyYAML is unavailable
    yaml = None  # type: ignore[assignment]

_SKILL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)


class InvalidSkillNameError(ValueError):
    """Raised when a skill name is malformed or attempts path traversal."""


class SkillNotFoundError(FileNotFoundError):
    """Raised when a requested skill directory or SKILL.md does not exist."""


@dataclass(frozen=True)
class SkillDefinition:
    """Metadata and instructions parsed from a skill's SKILL.md file."""

    name: str
    description: str
    path: Path
    body: str
    raw_content: str
    license: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    has_scripts: bool = False
    has_references: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize skill metadata without the full markdown body."""
        return {
            "name": self.name,
            "description": self.description,
            "license": self.license,
            "metadata": dict(self.metadata),
            "has_scripts": self.has_scripts,
            "has_references": self.has_references,
            "path": str(self.path),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize full skill definition including instructions body."""
        data = self.to_summary_dict()
        data["body"] = self.body
        return data


def get_default_skills_dir() -> Path:
    """Return the default advisor `.agents/skills` directory."""
    return Path(__file__).resolve().parents[2] / ".agents" / "skills"


def validate_skill_name(name: str) -> str:
    """Validate and normalize a skill name, preventing path traversal.

    Raises:
        InvalidSkillNameError: If the name is empty, contains path separators,
            traversal segments, null bytes, or disallowed characters.
    """
    if not isinstance(name, str):
        raise InvalidSkillNameError("Skill name must be a string.")

    cleaned = name.strip()
    if not cleaned:
        raise InvalidSkillNameError("Skill name must not be empty.")

    if "\x00" in cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise InvalidSkillNameError(f"Invalid skill name '{name}': path traversal is not allowed.")

    if not _SKILL_NAME_RE.match(cleaned):
        raise InvalidSkillNameError(
            f"Invalid skill name '{name}': must match {_SKILL_NAME_RE.pattern}."
        )

    return cleaned


def _parse_frontmatter_fallback(raw_frontmatter: str) -> dict[str, Any]:
    """Minimal YAML frontmatter fallback parser when PyYAML is not installed."""
    result: dict[str, Any] = {}
    current_key: str | None = None
    folded_lines: list[str] = []

    def _flush() -> None:
        nonlocal current_key, folded_lines
        if current_key is not None:
            result[current_key] = " ".join(line.strip() for line in folded_lines if line.strip())
            current_key = None
            folded_lines = []

    for line in raw_frontmatter.splitlines():
        if current_key is not None and (line.startswith(" ") or line.startswith("\t") or not line.strip()):
            folded_lines.append(line)
            continue
        _flush()
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if val in (">", ">-", "|", "|-"):
            current_key = key
            folded_lines = []
        else:
            result[key] = val.strip('"').strip("'")

    _flush()
    return result


def parse_skill_markdown(content: str, fallback_name: str) -> tuple[dict[str, Any], str]:
    """Extract YAML frontmatter dictionary and markdown body from SKILL.md content."""
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return {"name": fallback_name, "description": ""}, content.strip()

    raw_fm = match.group(1)
    body = content[match.end():].strip()

    parsed: Any = None
    if yaml is not None:
        try:
            parsed = yaml.safe_load(raw_fm)
        except Exception:
            parsed = _parse_frontmatter_fallback(raw_fm)
    else:  # pragma: no cover
        parsed = _parse_frontmatter_fallback(raw_fm)

    if not isinstance(parsed, dict):
        parsed = {}

    return parsed, body


def _load_skill_from_dir(skill_dir: Path, dir_name: str) -> SkillDefinition:
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        raise SkillNotFoundError(f"Skill '{dir_name}' is missing SKILL.md.")

    raw_content = skill_md.read_text(encoding="utf-8")
    frontmatter, body = parse_skill_markdown(raw_content, fallback_name=dir_name)

    name = str(frontmatter.get("name") or dir_name).strip()
    description_raw = frontmatter.get("description") or ""
    description = " ".join(str(description_raw).split()).strip()
    license_val = frontmatter.get("license")
    license_str = str(license_val).strip() if license_val is not None else None
    metadata_raw = frontmatter.get("metadata")
    metadata = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}

    return SkillDefinition(
        name=name,
        description=description,
        path=skill_md,
        body=body,
        raw_content=raw_content,
        license=license_str,
        metadata=metadata,
        has_scripts=(skill_dir / "scripts").is_dir(),
        has_references=(skill_dir / "references").is_dir(),
    )


def list_skills(skills_dir: Path | str | None = None) -> list[SkillDefinition]:
    """Discover all valid skills in `skills_dir` (`*/SKILL.md`), sorted by name."""
    root = Path(skills_dir).resolve() if skills_dir is not None else get_default_skills_dir().resolve()
    if not root.is_dir():
        return []

    skills: list[SkillDefinition] = []
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        try:
            dir_name = validate_skill_name(entry.name)
        except InvalidSkillNameError:
            continue
        skill_md = entry / "SKILL.md"
        if not skill_md.is_file():
            continue
        skills.append(_load_skill_from_dir(entry, dir_name))

    skills.sort(key=lambda s: s.name)
    return skills


def get_skill(name: str, skills_dir: Path | str | None = None) -> SkillDefinition:
    """Load a single skill by validated name from `skills_dir`.

    Raises:
        InvalidSkillNameError: If `name` fails validation or escapes `skills_dir`.
        SkillNotFoundError: If no matching `SKILL.md` exists.
    """
    validated_name = validate_skill_name(name)
    root = Path(skills_dir).resolve() if skills_dir is not None else get_default_skills_dir().resolve()
    candidate_dir = (root / validated_name).resolve()

    if not candidate_dir.is_relative_to(root) or candidate_dir == root:
        raise InvalidSkillNameError(f"Skill path escapes skills directory: '{name}'.")

    if not candidate_dir.is_dir() or not (candidate_dir / "SKILL.md").is_file():
        raise SkillNotFoundError(f"Skill '{validated_name}' not found in {root}.")

    return _load_skill_from_dir(candidate_dir, validated_name)
