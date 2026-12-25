#!/usr/bin/env python3
"""CLI entrypoint for listing skills, checking Google Auth, logging in, and running Gemini CLI skill analyses."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from advisor.skills import (
    GeminiRunnerError,
    GeminiSkillRunner,
    InvalidSkillNameError,
    SkillNotFoundError,
    check_auth_status,
    list_skills,
    start_google_auth_login,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for `run_skill_analysis.py`."""
    parser = argparse.ArgumentParser(
        prog="run_skill_analysis.py",
        description="Discover advisor skills, manage Gemini CLI Google Auth, and run skill analyses.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        dest="list_skills",
        help="List all discovered advisor skills.",
    )
    parser.add_argument(
        "--auth-status",
        action="store_true",
        help="Check Gemini CLI availability and Google authentication readiness.",
    )
    parser.add_argument(
        "--login",
        action="store_true",
        help="Initiate the sanctioned Gemini CLI Google OAuth login flow.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="With --login, print the login command and instructions without launching the interactive CLI.",
    )
    parser.add_argument(
        "--skill",
        type=str,
        default=None,
        help="Name of the advisor skill to execute (e.g. 'sepa-strategy').",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Target ticker symbol for skill analysis (e.g. 'NVDA', 'AAPL').",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Optional additional prompt or question passed to the skill.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional Gemini model ID (e.g. 'auto', 'gemini-2.5-pro', 'gemini-3.5-flash').",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Timeout in seconds for Gemini CLI execution (default: 120).",
    )
    parser.add_argument(
        "--approval-mode",
        type=str,
        default="plan",
        choices=["plan", "default", "auto_edit", "yolo"],
        help="Gemini CLI tool approval mode (default: 'plan' read-only).",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        default="json",
        choices=["json", "text"],
        help="Gemini CLI output format (default: 'json').",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    return parser


def _print_error(message: str, as_json: bool) -> None:
    if as_json:
        print(json.dumps({"status": "error", "error": message}, indent=2))
    else:
        print(f"Error: {message}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_skills:
        skills = list_skills()
        if args.as_json:
            print(
                json.dumps(
                    {
                        "status": "ok",
                        "count": len(skills),
                        "skills": [s.to_summary_dict() for s in skills],
                    },
                    indent=2,
                )
            )
        else:
            print(f"Discovered {len(skills)} advisor skills:")
            for skill in skills:
                short_desc = (
                    skill.description[:97] + "..."
                    if len(skill.description) > 100
                    else skill.description
                )
                print(f"  - {skill.name}: {short_desc}")
        return 0

    if args.auth_status:
        status = check_auth_status()
        if args.as_json:
            print(json.dumps({"status": "ok", "auth": status.to_dict()}, indent=2))
        else:
            print(f"Ready:          {status.ready}")
            print(f"CLI available:  {status.cli_available} ({status.cli_path or 'not found'})")
            print(f"Authenticated:  {status.authenticated} (method: {status.auth_method or 'none'})")
            print(f"Selected type:  {status.selected_auth_type or 'none'}")
            print(f"Instructions:   {status.instructions}")
        return 0 if status.ready else 1

    if args.login:
        interactive = not (args.non_interactive or args.as_json)
        login_info = start_google_auth_login(interactive=interactive)
        if args.as_json:
            print(json.dumps({"status": "ok" if login_info["cli_available"] else "error", "login": login_info}, indent=2))
        else:
            print(login_info["instructions"])
            print(f"Command: {login_info['command_str']}")
        return 0 if login_info["cli_available"] else 1

    if args.skill:
        runner = GeminiSkillRunner(default_approval_mode=args.approval_mode)
        try:
            result = runner.run(
                skill_name=args.skill,
                ticker=args.ticker,
                prompt=args.prompt,
                model=args.model,
                timeout=args.timeout,
                output_format=args.output_format,
                approval_mode=args.approval_mode,
            )
        except (InvalidSkillNameError, SkillNotFoundError, GeminiRunnerError, ValueError) as exc:
            _print_error(str(exc), as_json=args.as_json)
            return 1

        if args.as_json:
            print(json.dumps({"status": "ok", "analysis": result.to_dict()}, indent=2))
        else:
            print(result.response)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
