"""Safe headless Gemini CLI skill runner for advisor analysis skills."""

from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from advisor.data.validator import validate_ticker
from advisor.skills.google_auth import (
    build_subprocess_env,
    check_auth_status,
    find_gemini_cli,
)
from advisor.skills.registry import SkillDefinition, get_skill

VALID_OUTPUT_FORMATS = frozenset({"json", "text"})
VALID_APPROVAL_MODES = frozenset({"plan", "default", "auto_edit", "yolo"})
_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}$")
_AUTH_ERROR_PATTERNS = (
    "not authenticated",
    "unauthenticated",
    "authentication required",
    "login required",
    "invalid api key",
    "api_key_invalid",
    "api key not valid",
    "please set an auth method",
    "oauth",
    "401 unauthorized",
)

MIN_TIMEOUT_SECONDS = 1
MAX_TIMEOUT_SECONDS = 600


class GeminiRunnerError(RuntimeError):
    """Base exception for Gemini CLI skill execution errors."""


class GeminiCLINotFoundError(GeminiRunnerError):
    """Raised when the `gemini` CLI binary cannot be located."""


class GeminiAuthError(GeminiRunnerError):
    """Raised when Gemini CLI is not authenticated or credentials are rejected."""


class GeminiTimeoutError(GeminiRunnerError):
    """Raised when Gemini CLI execution exceeds the configured timeout."""


class GeminiExecutionError(GeminiRunnerError):
    """Raised when Gemini CLI returns a non-zero exit status or structured error."""


@dataclass(frozen=True)
class SkillAnalysisResult:
    """Structured result returned by `GeminiSkillRunner.run()`."""

    skill: str
    ticker: str | None
    model: str | None
    output_format: str
    approval_mode: str
    response: str
    session_id: str | None = None
    stats: dict[str, Any] | None = None
    warnings: tuple[Any, ...] = field(default_factory=tuple)
    returncode: int = 0
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize analysis result into a JSON-friendly dictionary."""
        return {
            "skill": self.skill,
            "ticker": self.ticker,
            "model": self.model,
            "output_format": self.output_format,
            "approval_mode": self.approval_mode,
            "response": self.response,
            "session_id": self.session_id,
            "stats": self.stats,
            "warnings": list(self.warnings),
            "returncode": self.returncode,
            "duration_seconds": round(self.duration_seconds, 3),
        }


def _looks_like_auth_error(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in _AUTH_ERROR_PATTERNS)


def _validate_model_name(model: str | None) -> str | None:
    if model is None:
        return None
    cleaned = model.strip()
    if not cleaned:
        return None
    if not _MODEL_NAME_RE.match(cleaned):
        raise ValueError(f"Invalid model identifier '{model}'.")
    return cleaned


def _validate_timeout(timeout: int | float) -> float:
    try:
        value = float(timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError("'timeout' must be a number.") from exc
    if value < MIN_TIMEOUT_SECONDS or value > MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"'timeout' must be between {MIN_TIMEOUT_SECONDS} and {MAX_TIMEOUT_SECONDS} seconds."
        )
    return value


class GeminiSkillRunner:
    """Invoke advisor `.agents/skills` via headless `gemini` CLI (`subprocess.run([...])`)."""

    def __init__(
        self,
        skills_dir: Path | str | None = None,
        cli_path: str | None = None,
        cwd: Path | str | None = None,
        default_timeout: int = 120,
        default_approval_mode: str = "plan",
        gemini_home: Path | str | None = None,
        env: Mapping[str, str] | None = None,
        home_dir: Path | None = None,
    ) -> None:
        if default_approval_mode not in VALID_APPROVAL_MODES:
            raise ValueError(
                f"Invalid default_approval_mode '{default_approval_mode}'. "
                f"Expected one of {sorted(VALID_APPROVAL_MODES)}."
            )
        self.skills_dir = Path(skills_dir) if skills_dir is not None else None
        self.cli_path = cli_path
        self.cwd = Path(cwd) if cwd is not None else Path(__file__).resolve().parents[2]
        self.default_timeout = _validate_timeout(default_timeout)
        self.default_approval_mode = default_approval_mode
        self.gemini_home = Path(gemini_home) if gemini_home is not None else None
        self.env = env
        self.home_dir = home_dir

    @staticmethod
    def build_prompt(
        skill: SkillDefinition,
        ticker: str | None = None,
        user_prompt: str | None = None,
    ) -> str:
        """Build the headless prompt embedding the selected SKILL.md instructions and context."""
        sections: list[str] = [
            f"You are executing the advisor analysis skill '{skill.name}'.",
            "Follow the skill instructions below carefully and produce a clear, structured analysis.",
            "",
            f"=== SKILL INSTRUCTIONS ({skill.name}) ===",
            skill.body,
            "=== END SKILL INSTRUCTIONS ===",
            "",
            "=== ANALYSIS REQUEST ===",
        ]
        if ticker:
            sections.append(f"Target Ticker: {ticker}")
        if user_prompt and user_prompt.strip():
            sections.append(f"Additional Instructions: {user_prompt.strip()}")
        elif ticker:
            sections.append(f"Run the '{skill.name}' analysis for {ticker}.")
        else:
            sections.append(f"Run the '{skill.name}' analysis.")

        return "\n".join(sections)

    def build_command(
        self,
        prompt: str,
        model: str | None = None,
        output_format: str = "json",
        approval_mode: str | None = None,
        skip_trust: bool = True,
        cli_path: str | None = None,
    ) -> list[str]:
        """Construct the exact `gemini` CLI argument vector (never a shell string)."""
        if output_format not in VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"Invalid output_format '{output_format}'. Expected one of {sorted(VALID_OUTPUT_FORMATS)}."
            )
        mode = approval_mode or self.default_approval_mode
        if mode not in VALID_APPROVAL_MODES:
            raise ValueError(
                f"Invalid approval_mode '{mode}'. Expected one of {sorted(VALID_APPROVAL_MODES)}."
            )
        validated_model = _validate_model_name(model)

        resolved_cli = cli_path or find_gemini_cli(
            cli_path=self.cli_path,
            env=self.env,
            home_dir=self.home_dir,
        )
        if not resolved_cli:
            raise GeminiCLINotFoundError(
                "Gemini CLI ('gemini') not found. Install '@google/gemini-cli' or set GEMINI_CLI_BIN."
            )

        cmd: list[str] = [
            resolved_cli,
            "-p",
            prompt,
            "-o",
            output_format,
            "--approval-mode",
            mode,
        ]
        if skip_trust:
            cmd.append("--skip-trust")
        if validated_model:
            cmd.extend(["-m", validated_model])

        return cmd

    @staticmethod
    def parse_output(
        stdout: str,
        output_format: str,
    ) -> tuple[str, str | None, dict[str, Any] | None, tuple[Any, ...], dict[str, Any] | None]:
        """Parse Gemini CLI stdout according to `output_format`.

        Returns:
            `(response_text, session_id, stats, warnings, error_obj)`
        """
        cleaned = stdout.strip()
        if output_format == "text" or not cleaned:
            return cleaned, None, None, (), None

        payload: Any = None
        try:
            payload = json.loads(cleaned)
        except ValueError:
            # Handle any leading diagnostic lines before the JSON object
            first_brace = cleaned.find("{")
            last_brace = cleaned.rfind("}")
            if first_brace != -1 and last_brace > first_brace:
                try:
                    payload = json.loads(cleaned[first_brace : last_brace + 1])
                except ValueError:
                    payload = None

        if not isinstance(payload, dict):
            return cleaned, None, None, (), None

        session_id = payload.get("session_id")
        session_id_str = str(session_id) if session_id is not None else None

        stats_raw = payload.get("stats")
        stats = dict(stats_raw) if isinstance(stats_raw, dict) else None

        warnings_raw = payload.get("warnings")
        warnings = tuple(warnings_raw) if isinstance(warnings_raw, list) else ()

        error_raw = payload.get("error")
        error_obj = dict(error_raw) if isinstance(error_raw, dict) else None

        response_raw = payload.get("response")
        response_text = str(response_raw) if response_raw is not None else ""

        return response_text, session_id_str, stats, warnings, error_obj

    def run(
        self,
        skill_name: str,
        ticker: str | None = None,
        prompt: str | None = None,
        model: str | None = None,
        timeout: int | float | None = None,
        output_format: str = "json",
        approval_mode: str | None = None,
        skip_trust: bool = True,
        check_auth: bool = True,
    ) -> SkillAnalysisResult:
        """Execute a discovered advisor skill via headless Gemini CLI.

        Raises:
            InvalidSkillNameError: On unsafe skill names.
            SkillNotFoundError: When the skill does not exist.
            ValueError: On invalid ticker, model, timeout, output_format, or approval_mode.
            GeminiCLINotFoundError: When `gemini` binary is missing.
            GeminiAuthError: When Gemini CLI is unauthenticated or rejects credentials.
            GeminiTimeoutError: When execution exceeds `timeout`.
            GeminiExecutionError: When Gemini CLI exits non-zero or reports an error.
        """
        skill = get_skill(skill_name, skills_dir=self.skills_dir)

        validated_ticker: str | None = None
        if ticker is not None and str(ticker).strip():
            validated_ticker = validate_ticker(str(ticker))

        if output_format not in VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"Invalid output_format '{output_format}'. Expected one of {sorted(VALID_OUTPUT_FORMATS)}."
            )
        effective_mode = approval_mode or self.default_approval_mode
        if effective_mode not in VALID_APPROVAL_MODES:
            raise ValueError(
                f"Invalid approval_mode '{effective_mode}'. Expected one of {sorted(VALID_APPROVAL_MODES)}."
            )
        validated_model = _validate_model_name(model)
        effective_timeout = (
            _validate_timeout(timeout) if timeout is not None else self.default_timeout
        )

        auth_status = check_auth_status(
            gemini_home=self.gemini_home,
            env=self.env,
            cli_path=self.cli_path,
            home_dir=self.home_dir,
        )
        if not auth_status.cli_available or not auth_status.cli_path:
            raise GeminiCLINotFoundError(auth_status.instructions)
        if check_auth and not auth_status.authenticated:
            raise GeminiAuthError(auth_status.instructions)

        full_prompt = self.build_prompt(skill=skill, ticker=validated_ticker, user_prompt=prompt)
        cmd = self.build_command(
            prompt=full_prompt,
            model=validated_model,
            output_format=output_format,
            approval_mode=effective_mode,
            skip_trust=skip_trust,
            cli_path=auth_status.cli_path,
        )
        proc_env = build_subprocess_env(cli_path=auth_status.cli_path, base_env=self.env)

        started_at = time.monotonic()
        try:
            completed = subprocess.run(
                cmd,
                cwd=str(self.cwd),
                env=proc_env,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GeminiCLINotFoundError(
                f"Gemini CLI executable not found at '{auth_status.cli_path}'."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise GeminiTimeoutError(
                f"Gemini CLI timed out after {effective_timeout:.0f}s running skill '{skill.name}'."
            ) from exc

        duration = time.monotonic() - started_at
        response_text, session_id, stats, warnings, error_obj = self.parse_output(
            completed.stdout or "",
            output_format=output_format,
        )

        if error_obj is not None:
            err_msg = str(error_obj.get("message") or error_obj.get("type") or "Gemini CLI error")
            if _looks_like_auth_error(err_msg):
                raise GeminiAuthError(f"Gemini CLI authentication error: {err_msg}")
            raise GeminiExecutionError(f"Gemini CLI error: {err_msg}")

        if completed.returncode != 0:
            stderr_summary = (completed.stderr or "").strip()
            combined = f"{stderr_summary}\n{response_text}".strip()
            if _looks_like_auth_error(combined):
                raise GeminiAuthError(
                    "Gemini CLI authentication failed. Run 'gemini' -> '/auth' -> 'Login with Google'."
                )
            detail = stderr_summary or response_text or f"exit code {completed.returncode}"
            raise GeminiExecutionError(
                f"Gemini CLI exited with code {completed.returncode}: {detail[:500]}"
            )

        return SkillAnalysisResult(
            skill=skill.name,
            ticker=validated_ticker,
            model=validated_model,
            output_format=output_format,
            approval_mode=effective_mode,
            response=response_text,
            session_id=session_id,
            stats=stats,
            warnings=warnings,
            returncode=completed.returncode,
            duration_seconds=duration,
        )
