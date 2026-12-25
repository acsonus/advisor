"""Google Authentication and Gemini CLI environment manager.

Security invariants:
- Never reads or logs credential file contents (`oauth_creds.json`, `gemini-credentials.json`,
  `google_accounts.json`, or `GOOGLE_APPLICATION_CREDENTIALS`). Only checks file presence.
- Never returns or logs secret environment variable values (`GEMINI_API_KEY`, `GOOGLE_API_KEY`).
- Never invokes shell commands with `shell=True`.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_NODE_VERSION_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


@dataclass(frozen=True)
class GoogleAuthStatus:
    """Snapshot of Gemini CLI availability and Google authentication readiness."""

    ready: bool
    cli_available: bool
    cli_path: str | None
    authenticated: bool
    auth_method: str | None
    selected_auth_type: str | None
    has_oauth_creds: bool
    has_encrypted_credentials: bool
    has_google_accounts: bool
    has_gemini_api_key_env: bool
    has_google_api_key_env: bool
    has_vertex_env: bool
    has_service_account_env: bool
    login_command: tuple[str, ...]
    instructions: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict with zero secret values."""
        return {
            "ready": self.ready,
            "cli_available": self.cli_available,
            "cli_path": self.cli_path,
            "authenticated": self.authenticated,
            "auth_method": self.auth_method,
            "selected_auth_type": self.selected_auth_type,
            "has_oauth_creds": self.has_oauth_creds,
            "has_encrypted_credentials": self.has_encrypted_credentials,
            "has_google_accounts": self.has_google_accounts,
            "has_gemini_api_key_env": self.has_gemini_api_key_env,
            "has_google_api_key_env": self.has_google_api_key_env,
            "has_vertex_env": self.has_vertex_env,
            "has_service_account_env": self.has_service_account_env,
            "login_command": list(self.login_command),
            "instructions": self.instructions,
        }


def _node_version_key(version_dir_name: str) -> tuple[int, int, int]:
    match = _NODE_VERSION_RE.match(version_dir_name)
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_gemini_cli(
    cli_path: str | None = None,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> str | None:
    """Resolve the `gemini` CLI executable path.

    Resolution order:
    1. Explicit `cli_path` argument (if provided and executable).
    2. `GEMINI_CLI_BIN` environment variable override.
    3. `shutil.which("gemini")` using `PATH`.
    4. Newest NVM Node binary: `~/.nvm/versions/node/*/bin/gemini`.
    """
    active_env = env if env is not None else os.environ

    if cli_path:
        candidate = Path(cli_path).expanduser()
        return str(candidate) if _is_executable_file(candidate) else None

    env_override = (active_env.get("GEMINI_CLI_BIN") or "").strip()
    if env_override:
        candidate = Path(env_override).expanduser()
        if _is_executable_file(candidate):
            return str(candidate)

    which_path = shutil.which("gemini", path=active_env.get("PATH"))
    if which_path:
        return which_path

    base_home = home_dir if home_dir is not None else Path.home()
    nvm_node_dir = base_home / ".nvm" / "versions" / "node"
    if nvm_node_dir.is_dir():
        version_dirs = sorted(
            (p for p in nvm_node_dir.iterdir() if p.is_dir()),
            key=lambda p: _node_version_key(p.name),
            reverse=True,
        )
        for vdir in version_dirs:
            candidate = vdir / "bin" / "gemini"
            if _is_executable_file(candidate):
                return str(candidate)

    return None


def build_subprocess_env(
    cli_path: str | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess environment with the `gemini` binary directory prepended to `PATH`.

    Prepending the binary's parent directory ensures `#!/usr/bin/env node` resolves
    when running from non-interactive shells (e.g. Flask workers or systemd).
    """
    env_copy = dict(base_env if base_env is not None else os.environ)
    if cli_path:
        bin_dir = str(Path(cli_path).expanduser().parent)
        current_path = env_copy.get("PATH", "")
        path_parts = [p for p in current_path.split(os.pathsep) if p]
        if bin_dir not in path_parts:
            env_copy["PATH"] = os.pathsep.join([bin_dir, *path_parts]) if path_parts else bin_dir
    return env_copy


def _read_selected_auth_type(gemini_home: Path) -> str | None:
    """Read only `security.auth.selectedType` from `~/.gemini/settings.json`."""
    settings_file = gemini_home / "settings.json"
    if not settings_file.is_file():
        return None
    try:
        data = json.loads(settings_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    security = data.get("security")
    if not isinstance(security, dict):
        return None
    auth = security.get("auth")
    if not isinstance(auth, dict):
        return None
    selected = auth.get("selectedType")
    return str(selected).strip() if isinstance(selected, str) and selected.strip() else None


def build_google_auth_command(
    cli_path: str | None = None,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> list[str]:
    """Return the sanctioned argv list to launch Gemini CLI for Google OAuth login.

    Gemini CLI has no headless OAuth flag; Google OAuth (`oauth-personal`) is completed
    interactively inside `gemini` via `/auth` -> "Login with Google".
    """
    resolved = find_gemini_cli(cli_path=cli_path, env=env, home_dir=home_dir)
    return [resolved or "gemini"]


def check_auth_status(
    gemini_home: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    cli_path: str | None = None,
    home_dir: Path | None = None,
) -> GoogleAuthStatus:
    """Inspect Gemini CLI availability and Google authentication readiness without leaking secrets."""
    active_env = env if env is not None else os.environ
    base_home = home_dir if home_dir is not None else Path.home()
    resolved_gemini_home = (
        Path(gemini_home).expanduser() if gemini_home is not None else (base_home / ".gemini")
    )

    resolved_cli = find_gemini_cli(cli_path=cli_path, env=active_env, home_dir=base_home)
    cli_available = resolved_cli is not None

    # Presence-only checks on environment variables (never read/return values)
    has_gemini_api_key_env = bool((active_env.get("GEMINI_API_KEY") or "").strip())
    has_google_api_key_env = bool((active_env.get("GOOGLE_API_KEY") or "").strip())
    has_vertex_env = bool(
        (active_env.get("GOOGLE_CLOUD_PROJECT") or "").strip()
        and (active_env.get("GOOGLE_CLOUD_LOCATION") or "").strip()
    )
    service_account_path_raw = (active_env.get("GOOGLE_APPLICATION_CREDENTIALS") or "").strip()
    has_service_account_env = bool(service_account_path_raw)

    # Presence-only checks on ~/.gemini/ credential files (never read token contents)
    has_oauth_creds = (resolved_gemini_home / "oauth_creds.json").is_file()
    has_encrypted_credentials = (resolved_gemini_home / "gemini-credentials.json").is_file()
    has_google_accounts = (resolved_gemini_home / "google_accounts.json").is_file()
    selected_auth_type = _read_selected_auth_type(resolved_gemini_home)

    authenticated = False
    auth_method: str | None = None

    if has_gemini_api_key_env:
        authenticated = True
        auth_method = "gemini-api-key"
    elif has_google_api_key_env:
        authenticated = True
        auth_method = "google-api-key"
    elif has_vertex_env:
        authenticated = True
        auth_method = "vertex-ai"
    elif has_service_account_env:
        authenticated = True
        auth_method = "google-application-credentials"
    elif has_oauth_creds or has_encrypted_credentials or has_google_accounts:
        authenticated = True
        if selected_auth_type:
            auth_method = selected_auth_type
        elif has_oauth_creds or has_google_accounts:
            auth_method = "oauth-personal"
        else:
            auth_method = "gemini-credentials"

    login_cmd = tuple(build_google_auth_command(cli_path=resolved_cli, env=active_env, home_dir=base_home))
    ready = cli_available and authenticated

    if not cli_available:
        instructions = (
            "Gemini CLI ('gemini') was not found. Install '@google/gemini-cli' "
            "(e.g. 'npm install -g @google/gemini-cli') or set GEMINI_CLI_BIN to its path."
        )
    elif not authenticated:
        instructions = (
            f"Gemini CLI is installed at '{resolved_cli}' but not authenticated. "
            f"Run '{shlex.join(login_cmd)}' in an interactive terminal, then type '/auth' "
            "and select 'Login with Google' (or set the GEMINI_API_KEY environment variable)."
        )
    else:
        instructions = (
            f"Gemini CLI is ready (auth method: {auth_method}). "
            f"To switch accounts, run '{shlex.join(login_cmd)}' and enter '/auth'."
        )

    return GoogleAuthStatus(
        ready=ready,
        cli_available=cli_available,
        cli_path=resolved_cli,
        authenticated=authenticated,
        auth_method=auth_method,
        selected_auth_type=selected_auth_type,
        has_oauth_creds=has_oauth_creds,
        has_encrypted_credentials=has_encrypted_credentials,
        has_google_accounts=has_google_accounts,
        has_gemini_api_key_env=has_gemini_api_key_env,
        has_google_api_key_env=has_google_api_key_env,
        has_vertex_env=has_vertex_env,
        has_service_account_env=has_service_account_env,
        login_command=login_cmd,
        instructions=instructions,
    )


def start_google_auth_login(
    interactive: bool = False,
    cli_path: str | None = None,
    gemini_home: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Initiate or return instructions for the sanctioned Gemini CLI Google OAuth flow.

    When `interactive=True` (CLI usage), spawns the `gemini` interactive binary directly
    without `shell=True` so the user can run `/auth` -> "Login with Google".
    When `interactive=False` (HTTP API usage), returns the exact command and instructions
    without blocking the server process.
    """
    status = check_auth_status(
        gemini_home=gemini_home,
        env=env,
        cli_path=cli_path,
        home_dir=home_dir,
    )
    command = list(status.login_command)
    command_str = shlex.join(command)

    if not status.cli_available:
        return {
            "started": False,
            "interactive_required": True,
            "cli_available": False,
            "command": command,
            "command_str": command_str,
            "instructions": status.instructions,
            "auth_status": status.to_dict(),
        }

    login_instructions = (
        f"Run '{command_str}' in an interactive terminal, enter '/auth', "
        "and select 'Login with Google' to complete the sanctioned Google OAuth browser flow."
    )

    if not interactive:
        return {
            "started": False,
            "interactive_required": True,
            "cli_available": True,
            "command": command,
            "command_str": command_str,
            "instructions": login_instructions,
            "auth_status": status.to_dict(),
        }

    proc_env = build_subprocess_env(cli_path=status.cli_path, base_env=env)
    completed = subprocess.run(command, env=proc_env, check=False)
    refreshed = check_auth_status(
        gemini_home=gemini_home,
        env=env,
        cli_path=status.cli_path,
        home_dir=home_dir,
    )
    return {
        "started": True,
        "interactive_required": True,
        "cli_available": True,
        "returncode": completed.returncode,
        "command": command,
        "command_str": command_str,
        "instructions": login_instructions,
        "auth_status": refreshed.to_dict(),
    }
