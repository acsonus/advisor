"""Unit, CLI, and Flask API tests for advisor.skills (registry, Google Auth, Gemini CLI runner)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from advisor.api import create_app
from advisor.skills import (
    GeminiAuthError,
    GeminiCLINotFoundError,
    GeminiExecutionError,
    GeminiSkillRunner,
    GeminiTimeoutError,
    InvalidSkillNameError,
    SkillAnalysisResult,
    SkillNotFoundError,
    build_google_auth_command,
    build_subprocess_env,
    check_auth_status,
    find_gemini_cli,
    get_skill,
    list_skills,
    start_google_auth_login,
    validate_skill_name,
)
import run_skill_analysis


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# ---------------------------------------------------------------------------
# 1. Skill Registry Tests
# ---------------------------------------------------------------------------


class TestSkillRegistry:
    def test_discovers_real_advisor_skills(self):
        skills = list_skills()
        assert len(skills) >= 40
        names = {s.name for s in skills}
        assert "sepa-strategy" in names
        assert "market-regime-analysis" in names
        assert "trading-setup" in names

        sepa = get_skill("sepa-strategy")
        assert sepa.name == "sepa-strategy"
        assert "SEPA" in sepa.description
        assert "# SEPA Strategy Analysis" in sepa.body
        assert sepa.has_references is True

    def test_custom_skills_dir_frontmatter_and_flags(self, tmp_path: Path):
        skill_dir = tmp_path / "alpha-check"
        (skill_dir / "scripts").mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: alpha-check\n"
            "description: >\n"
            "  Evaluate alpha signals\n"
            "  across daily bars.\n"
            "license: MIT\n"
            "metadata:\n"
            "  pack: trading-skills\n"
            "---\n\n"
            "# Alpha Check\nRun step 1.\n",
            encoding="utf-8",
        )

        skills = list_skills(skills_dir=tmp_path)
        assert len(skills) == 1
        skill = skills[0]
        assert skill.name == "alpha-check"
        assert skill.description == "Evaluate alpha signals across daily bars."
        assert skill.license == "MIT"
        assert skill.metadata == {"pack": "trading-skills"}
        assert skill.has_scripts is True
        assert skill.has_references is False
        assert "# Alpha Check" in skill.body

    @pytest.mark.parametrize(
        "bad_name",
        [
            "",
            "   ",
            "../etc/passwd",
            "..\\windows\\system32",
            "..",
            ".hidden",
            "a/b",
            "a\\b",
            "skill\x00name",
            "skill name with spaces",
            "-leading-dash",
        ],
    )
    def test_rejects_path_traversal_and_invalid_names(self, bad_name: str):
        with pytest.raises(InvalidSkillNameError):
            validate_skill_name(bad_name)
        with pytest.raises(InvalidSkillNameError):
            get_skill(bad_name)

    def test_unknown_skill_raises_not_found(self, tmp_path: Path):
        with pytest.raises(SkillNotFoundError):
            get_skill("nonexistent-skill", skills_dir=tmp_path)


# ---------------------------------------------------------------------------
# 2. Google Auth & CLI Discovery Tests
# ---------------------------------------------------------------------------


class TestGoogleAuth:
    def test_find_gemini_cli_env_override_and_nvm_fallback(self, tmp_path: Path):
        # 1. Explicit GEMINI_CLI_BIN override
        custom_bin = _make_executable(tmp_path / "custom" / "gemini")
        resolved = find_gemini_cli(env={"GEMINI_CLI_BIN": str(custom_bin), "PATH": ""}, home_dir=tmp_path)
        assert resolved == str(custom_bin)

        # 2. NVM fallback picks highest semver
        _make_executable(tmp_path / ".nvm" / "versions" / "node" / "v20.11.0" / "bin" / "gemini")
        newest = _make_executable(tmp_path / ".nvm" / "versions" / "node" / "v26.13.1" / "bin" / "gemini")
        resolved_nvm = find_gemini_cli(env={"PATH": ""}, home_dir=tmp_path)
        assert resolved_nvm == str(newest)

    def test_build_subprocess_env_prepends_cli_dir(self):
        env = build_subprocess_env("/opt/node/v26/bin/gemini", base_env={"PATH": "/usr/bin:/bin"})
        parts = env["PATH"].split(os.pathsep)
        assert parts[0] == "/opt/node/v26/bin"
        assert "/usr/bin" in parts

    def test_check_auth_status_env_api_key_never_leaks_secret(self, tmp_path: Path):
        fake_cli = _make_executable(tmp_path / "bin" / "gemini")
        secret_value = "AIzaSySUPER_SECRET_DO_NOT_LEAK_12345"
        status = check_auth_status(
            gemini_home=tmp_path / ".gemini",
            env={"GEMINI_API_KEY": secret_value, "PATH": ""},
            cli_path=str(fake_cli),
            home_dir=tmp_path,
        )
        assert status.ready is True
        assert status.cli_available is True
        assert status.authenticated is True
        assert status.auth_method == "gemini-api-key"
        assert status.has_gemini_api_key_env is True

        serialized = json.dumps(status.to_dict())
        assert secret_value not in serialized
        assert secret_value not in repr(status)

    def test_check_auth_status_oauth_and_encrypted_creds_without_reading_tokens(self, tmp_path: Path):
        fake_cli = _make_executable(tmp_path / "bin" / "gemini")
        gemini_home = tmp_path / ".gemini"
        gemini_home.mkdir()
        secret_token = "ya29.SECRET_OAUTH_ACCESS_TOKEN_99999"
        (gemini_home / "oauth_creds.json").write_text(
            json.dumps({"access_token": secret_token}), encoding="utf-8"
        )
        (gemini_home / "settings.json").write_text(
            json.dumps({"security": {"auth": {"selectedType": "oauth-personal"}}}),
            encoding="utf-8",
        )

        status = check_auth_status(
            gemini_home=gemini_home,
            env={"PATH": ""},
            cli_path=str(fake_cli),
            home_dir=tmp_path,
        )
        assert status.ready is True
        assert status.authenticated is True
        assert status.auth_method == "oauth-personal"
        assert status.selected_auth_type == "oauth-personal"
        assert status.has_oauth_creds is True
        assert secret_token not in json.dumps(status.to_dict())

    def test_check_auth_status_unauthenticated_and_missing_cli(self, tmp_path: Path):
        gemini_home = tmp_path / ".gemini"
        gemini_home.mkdir()

        # Missing CLI
        missing = check_auth_status(gemini_home=gemini_home, env={"PATH": ""}, home_dir=tmp_path)
        assert missing.cli_available is False
        assert missing.ready is False
        assert "npm install -g @google/gemini-cli" in missing.instructions

        # CLI present, no credentials
        fake_cli = _make_executable(tmp_path / "bin" / "gemini")
        unauth = check_auth_status(
            gemini_home=gemini_home,
            env={"PATH": ""},
            cli_path=str(fake_cli),
            home_dir=tmp_path,
        )
        assert unauth.cli_available is True
        assert unauth.authenticated is False
        assert unauth.ready is False
        assert "/auth" in unauth.instructions

    def test_start_google_auth_login_non_interactive_and_interactive(self, tmp_path: Path):
        fake_cli = _make_executable(tmp_path / "bin" / "gemini")
        gemini_home = tmp_path / ".gemini"
        gemini_home.mkdir()

        cmd = build_google_auth_command(cli_path=str(fake_cli))
        assert cmd == [str(fake_cli)]

        # Non-interactive returns command & instructions without spawning subprocess
        info = start_google_auth_login(
            interactive=False,
            cli_path=str(fake_cli),
            gemini_home=gemini_home,
            env={"PATH": ""},
            home_dir=tmp_path,
        )
        assert info["cli_available"] is True
        assert info["started"] is False
        assert info["command"] == [str(fake_cli)]
        assert "/auth" in info["instructions"]

        # Interactive launches subprocess.run without shell=True
        with patch("advisor.skills.google_auth.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            interactive_info = start_google_auth_login(
                interactive=True,
                cli_path=str(fake_cli),
                gemini_home=gemini_home,
                env={"PATH": ""},
                home_dir=tmp_path,
            )
            assert interactive_info["started"] is True
            assert interactive_info["returncode"] == 0
            mock_run.assert_called_once()
            args, kwargs = mock_run.call_args
            assert args[0] == [str(fake_cli)]
            assert kwargs.get("shell", False) is False


# ---------------------------------------------------------------------------
# 3. GeminiSkillRunner Tests
# ---------------------------------------------------------------------------


class TestGeminiSkillRunner:
    def _make_runner(self, tmp_path: Path, authenticated: bool = True, with_cli: bool = True) -> GeminiSkillRunner:
        skills_dir = tmp_path / "skills"
        skill_dir = skills_dir / "sepa-strategy"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: sepa-strategy\ndescription: SEPA analysis\n---\n\n# SEPA\nCheck Stage 2.\n",
            encoding="utf-8",
        )
        gemini_home = tmp_path / ".gemini"
        gemini_home.mkdir(exist_ok=True)
        if authenticated:
            (gemini_home / "gemini-credentials.json").write_text("{}", encoding="utf-8")
            (gemini_home / "settings.json").write_text(
                json.dumps({"security": {"auth": {"selectedType": "oauth-personal"}}}),
                encoding="utf-8",
            )
        cli_path = str(_make_executable(tmp_path / "bin" / "gemini")) if with_cli else None
        return GeminiSkillRunner(
            skills_dir=skills_dir,
            cli_path=cli_path,
            cwd=tmp_path,
            gemini_home=gemini_home,
            env={"PATH": ""},
            home_dir=tmp_path,
        )

    def test_run_success_json_output_and_exact_cli_flags(self, tmp_path: Path):
        runner = self._make_runner(tmp_path)
        cli_json = json.dumps({
            "session_id": "sess-123",
            "response": "NVDA is in Stage 2 uptrend.",
            "stats": {"tokens": 420},
            "warnings": [],
        })

        with patch("advisor.skills.gemini_runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout=cli_json, stderr=""
            )
            result = runner.run(
                skill_name="sepa-strategy",
                ticker="nvda",
                prompt="Check VCP pivot",
                model="gemini-2.5-pro",
                timeout=45,
                output_format="json",
                approval_mode="plan",
            )

        assert result.skill == "sepa-strategy"
        assert result.ticker == "NVDA"
        assert result.model == "gemini-2.5-pro"
        assert result.response == "NVDA is in Stage 2 uptrend."
        assert result.session_id == "sess-123"
        assert result.stats == {"tokens": 420}
        assert result.returncode == 0

        mock_run.assert_called_once()
        cmd = mock_run.call_args.args[0]
        kwargs = mock_run.call_args.kwargs
        assert isinstance(cmd, list)
        assert kwargs.get("shell", False) is False
        assert kwargs["timeout"] == 45.0
        assert "-p" in cmd
        prompt_arg = cmd[cmd.index("-p") + 1]
        assert "Check Stage 2." in prompt_arg
        assert "Target Ticker: NVDA" in prompt_arg
        assert "Check VCP pivot" in prompt_arg
        assert cmd[cmd.index("-o") + 1] == "json"
        assert cmd[cmd.index("--approval-mode") + 1] == "plan"
        assert "--skip-trust" in cmd
        assert cmd[cmd.index("-m") + 1] == "gemini-2.5-pro"

    def test_run_success_text_output(self, tmp_path: Path):
        runner = self._make_runner(tmp_path)
        with patch("advisor.skills.gemini_runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=0, stdout="Plain text analysis output\n", stderr=""
            )
            result = runner.run(skill_name="sepa-strategy", output_format="text")

        assert result.output_format == "text"
        assert result.response == "Plain text analysis output"
        assert result.session_id is None

    def test_run_missing_cli_raises(self, tmp_path: Path):
        runner = self._make_runner(tmp_path, with_cli=False)
        with pytest.raises(GeminiCLINotFoundError):
            runner.run(skill_name="sepa-strategy", ticker="AAPL")

    def test_run_unauthenticated_raises(self, tmp_path: Path):
        runner = self._make_runner(tmp_path, authenticated=False)
        with pytest.raises(GeminiAuthError):
            runner.run(skill_name="sepa-strategy", ticker="AAPL")

    def test_run_timeout_raises(self, tmp_path: Path):
        runner = self._make_runner(tmp_path)
        with patch(
            "advisor.skills.gemini_runner.subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["gemini"], timeout=10),
        ):
            with pytest.raises(GeminiTimeoutError):
                runner.run(skill_name="sepa-strategy", ticker="AAPL", timeout=10)

    def test_run_json_auth_error_and_execution_error(self, tmp_path: Path):
        runner = self._make_runner(tmp_path)

        # Structured JSON auth error
        with patch("advisor.skills.gemini_runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[],
                returncode=1,
                stdout=json.dumps({"error": {"type": "AuthError", "message": "User not authenticated"}}),
                stderr="",
            )
            with pytest.raises(GeminiAuthError):
                runner.run(skill_name="sepa-strategy")

        # Non-zero exit with generic error
        with patch("advisor.skills.gemini_runner.subprocess.run") as mock_run:
            mock_run.return_value = subprocess.CompletedProcess(
                args=[], returncode=2, stdout="", stderr="Unexpected internal failure"
            )
            with pytest.raises(GeminiExecutionError):
                runner.run(skill_name="sepa-strategy")

    def test_run_rejects_invalid_inputs(self, tmp_path: Path):
        runner = self._make_runner(tmp_path)
        with pytest.raises(ValueError):
            runner.run(skill_name="sepa-strategy", ticker="BAD$$$")
        with pytest.raises(ValueError):
            runner.run(skill_name="sepa-strategy", approval_mode="unsafe_mode")
        with pytest.raises(ValueError):
            runner.run(skill_name="sepa-strategy", output_format="xml")
        with pytest.raises(ValueError):
            runner.run(skill_name="sepa-strategy", timeout=0)
        with pytest.raises(ValueError):
            runner.run(skill_name="sepa-strategy", model="bad model; rm -rf /")


# ---------------------------------------------------------------------------
# 4. Flask API Blueprint (/api/skills) Tests
# ---------------------------------------------------------------------------


@pytest.fixture
def client():
    app = create_app({"TESTING": True})
    with app.test_client() as test_client:
        yield test_client


class TestSkillsAPI:
    def test_get_skills_lists_discovered_skills(self, client):
        resp = client.get("/api/skills")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "ok"
        assert data["count"] >= 40
        assert any(s["name"] == "sepa-strategy" for s in data["skills"])

    def test_get_auth_status(self, client):
        resp = client.get("/api/skills/auth/status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "ok"
        assert "ready" in data["auth"]
        assert "cli_available" in data["auth"]
        assert "authenticated" in data["auth"]

    def test_post_auth_login_available_and_missing(self, client):
        with patch(
            "advisor.api.routes.start_google_auth_login",
            return_value={
                "started": False,
                "interactive_required": True,
                "cli_available": True,
                "command": ["/usr/local/bin/gemini"],
                "command_str": "/usr/local/bin/gemini",
                "instructions": "Run gemini and type /auth.",
            },
        ):
            resp = client.post("/api/skills/auth/login")
            assert resp.status_code == 200
            data = resp.get_json()
            assert data["status"] == "ok"
            assert data["login"]["command"] == ["/usr/local/bin/gemini"]

        with patch(
            "advisor.api.routes.start_google_auth_login",
            return_value={
                "started": False,
                "interactive_required": True,
                "cli_available": False,
                "command": ["gemini"],
                "command_str": "gemini",
                "instructions": "Gemini CLI not found.",
            },
        ):
            resp_missing = client.post("/api/skills/auth/login")
            assert resp_missing.status_code == 503

    def test_post_analyze_success(self, client):
        fake_result = SkillAnalysisResult(
            skill="sepa-strategy",
            ticker="NVDA",
            model="gemini-2.5-pro",
            output_format="json",
            approval_mode="plan",
            response="Stage 2 breakout confirmed.",
            session_id="sess-api-1",
            returncode=0,
            duration_seconds=1.25,
        )
        with patch.object(GeminiSkillRunner, "run", return_value=fake_result) as mock_run:
            resp = client.post(
                "/api/skills/analyze",
                json={"skill": "sepa-strategy", "ticker": "NVDA", "model": "gemini-2.5-pro"},
            )
            assert resp.status_code == 200
            data = resp.get_json()
            assert data["status"] == "ok"
            assert data["analysis"]["skill"] == "sepa-strategy"
            assert data["analysis"]["ticker"] == "NVDA"
            assert data["analysis"]["response"] == "Stage 2 breakout confirmed."
            mock_run.assert_called_once()

    def test_post_analyze_error_mappings(self, client):
        # Missing skill -> 400
        assert client.post("/api/skills/analyze", json={}).status_code == 400

        # Path traversal -> 400
        assert client.post("/api/skills/analyze", json={"skill": "../etc/passwd"}).status_code == 400

        # Unknown skill -> 404
        assert client.post("/api/skills/analyze", json={"skill": "does-not-exist-xyz"}).status_code == 404

        # Unauthenticated -> 401
        with patch.object(GeminiSkillRunner, "run", side_effect=GeminiAuthError("Not authenticated")):
            assert client.post("/api/skills/analyze", json={"skill": "sepa-strategy"}).status_code == 401

        # Missing CLI -> 503
        with patch.object(GeminiSkillRunner, "run", side_effect=GeminiCLINotFoundError("No gemini")):
            assert client.post("/api/skills/analyze", json={"skill": "sepa-strategy"}).status_code == 503

        # Timeout -> 504
        with patch.object(GeminiSkillRunner, "run", side_effect=GeminiTimeoutError("Timed out")):
            assert client.post("/api/skills/analyze", json={"skill": "sepa-strategy"}).status_code == 504

        # Execution failure -> 502
        with patch.object(GeminiSkillRunner, "run", side_effect=GeminiExecutionError("CLI failed")):
            assert client.post("/api/skills/analyze", json={"skill": "sepa-strategy"}).status_code == 502


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint (run_skill_analysis.py) Tests
# ---------------------------------------------------------------------------


class TestRunSkillAnalysisCLI:
    def test_cli_list_json(self, capsys):
        code = run_skill_analysis.main(["--list", "--json"])
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "ok"
        assert payload["count"] >= 40

    def test_cli_auth_status_json(self, capsys):
        code = run_skill_analysis.main(["--auth-status", "--json"])
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "ok"
        assert "ready" in payload["auth"]
        assert code in (0, 1)

    def test_cli_run_skill_json(self, capsys):
        fake_result = SkillAnalysisResult(
            skill="sepa-strategy",
            ticker="NVDA",
            model="auto",
            output_format="json",
            approval_mode="plan",
            response="Strong Stage 2 trend.",
        )
        with patch.object(GeminiSkillRunner, "run", return_value=fake_result):
            code = run_skill_analysis.main(
                ["--skill", "sepa-strategy", "--ticker", "NVDA", "--model", "auto", "--json"]
            )
        assert code == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "ok"
        assert payload["analysis"]["response"] == "Strong Stage 2 trend."
