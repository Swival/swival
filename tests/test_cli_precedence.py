"""What main() hands to the run when a flag and swival.toml disagree."""

import os
import sys

import pytest

from swival import agent


@pytest.fixture
def merged_args(tmp_path, monkeypatch):
    """Run the real main() up to the point where the agent would start."""

    def _run(config, *argv):
        (tmp_path / "swival.toml").write_text(config, encoding="utf-8")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        monkeypatch.setenv("SWIVAL_SKIP_ONBOARDING", "1")
        monkeypatch.setattr(
            sys, "argv", ["swival", "--base-dir", str(tmp_path), *argv, "task"]
        )
        seen = []

        def fake_run_main(args, report, _write_report, parser):
            seen.append(args)
            raise SystemExit(0)

        monkeypatch.setattr(agent, "_run_main", fake_run_main)
        with pytest.raises(SystemExit) as exit_info:
            agent.main()
        assert exit_info.value.code == 0
        return seen[0]

    return _run


@pytest.mark.parametrize(
    "config, flags, expected",
    [
        ("subagents = true", [], {"subagents": True}),
        ("subagents = true", ["--no-subagents"], {"no_subagents": True}),
        ("subagents = false", ["--subagents"], {"subagents": True}),
        ("no_system_prompt = true", [], {"no_system_prompt": True}),
        (
            "no_system_prompt = true",
            ["--system-prompt", "Hi"],
            {"system_prompt": "Hi", "no_system_prompt": False},
        ),
        ('system_prompt = "Hi"', ["--no-system-prompt"], {"no_system_prompt": True}),
        ("", [], {"trace_dir": None}),
        ('trace_dir = "traces"', [], {"trace_dir": "traces"}),
        ('trace_dir = "traces"', ["--trace-dir", "other"], {"trace_dir": "other"}),
    ],
)
def test_flags_win_over_the_config(merged_args, config, flags, expected):
    args = vars(merged_args(config, *flags))
    assert {key: args[key] for key in expected} == expected


def test_no_subagents_reaches_the_session(merged_args, tmp_path):
    from swival.config import args_to_session_kwargs

    args = merged_args("subagents = true", "--no-subagents")
    assert args_to_session_kwargs(args, str(tmp_path))["subagents"] is False


def test_trace_dir_expands_the_home_directory(merged_args, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert merged_args('trace_dir = "~/t"').trace_dir == str(tmp_path / "t")


def test_nono_gets_the_read_only_directories(merged_args, monkeypatch, tmp_path):
    grants = {}
    monkeypatch.setattr(
        "swival.sandbox_nono.maybe_reexec", lambda **kwargs: grants.update(kwargs)
    )
    merged_args("", "--add-dir-ro", str(tmp_path), "--skills-dir", "/some/skills")
    assert grants["read_dirs"] == [str(tmp_path), "/some/skills"]


@pytest.fixture
def run_cli(tmp_path, monkeypatch):
    """Run main() with a fake agent loop, and return the tools and settings it got."""

    def _run(*flags):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        monkeypatch.setenv("SWIVAL_SKIP_ONBOARDING", "1")
        argv = ["swival", "--base-dir", str(tmp_path / "work"), *flags]
        argv += ["--provider", "generic", "--base-url", "http://127.0.0.1:1/v1"]
        argv += ["--model", "m", "--max-context-tokens", "200000", "task"]
        (tmp_path / "work").mkdir()
        monkeypatch.setattr(sys, "argv", argv)
        seen = []

        def fake_loop(messages, tools, **kwargs):
            seen.append(({t["function"]["name"] for t in tools}, kwargs))
            return "done", False

        monkeypatch.setattr(agent, "run_agent_loop", fake_loop)
        agent.main()
        return seen[0]

    return _run


@pytest.mark.parametrize("commands, offered", [("all", True), ("ask", False)])
def test_run_python_is_only_offered_when_it_would_run(run_cli, commands, offered):
    tools, _ = run_cli("--commands", commands)
    assert "run_command" in tools
    assert ("run_python" in tools) is offered


@pytest.mark.skipif(sys.platform == "win32", reason="uses symlinks")
def test_allowed_command_is_not_a_link_the_model_could_change(
    run_cli, tmp_path, monkeypatch
):
    real = tmp_path / "real"
    real.write_text("#!/bin/sh\n")
    real.chmod(0o755)
    extra = tmp_path / "extra"
    extra.mkdir()
    (extra / "applet").symlink_to(real)
    monkeypatch.setenv("PATH", f"{extra}{os.pathsep}/usr/bin:/bin")
    _, settings = run_cli("--commands", "applet", "--add-dir", str(extra))
    assert settings["resolved_commands"]["applet"] == str(real)
