"""Advisor skills discovery, Google Auth management, and Gemini CLI execution."""

from advisor.skills.gemini_runner import (
    VALID_APPROVAL_MODES,
    VALID_OUTPUT_FORMATS,
    GeminiAuthError,
    GeminiCLINotFoundError,
    GeminiExecutionError,
    GeminiRunnerError,
    GeminiSkillRunner,
    GeminiTimeoutError,
    SkillAnalysisResult,
)
from advisor.skills.google_auth import (
    GoogleAuthStatus,
    build_google_auth_command,
    build_subprocess_env,
    check_auth_status,
    find_gemini_cli,
    start_google_auth_login,
)
from advisor.skills.registry import (
    InvalidSkillNameError,
    SkillDefinition,
    SkillNotFoundError,
    get_default_skills_dir,
    get_skill,
    list_skills,
    validate_skill_name,
)

__all__ = [
    "GeminiAuthError",
    "GeminiCLINotFoundError",
    "GeminiExecutionError",
    "GeminiRunnerError",
    "GeminiSkillRunner",
    "GeminiTimeoutError",
    "GoogleAuthStatus",
    "InvalidSkillNameError",
    "SkillAnalysisResult",
    "SkillDefinition",
    "SkillNotFoundError",
    "VALID_APPROVAL_MODES",
    "VALID_OUTPUT_FORMATS",
    "build_google_auth_command",
    "build_subprocess_env",
    "check_auth_status",
    "find_gemini_cli",
    "get_default_skills_dir",
    "get_skill",
    "list_skills",
    "start_google_auth_login",
    "validate_skill_name",
]
