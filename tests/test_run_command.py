"""Tests for the run_command tool."""

import errno
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from conftest import (
    GROUP_LEADER_SCRIPT,
    ScriptedLLM,
    interrupt_once_started,
    make_message,
    make_tool_call,
    process_group_is_gone,
    read_pgid,
    run_command as _run_command,
    which_or_skip as _which,
)
from swival.tools import (
    DEFAULT_TIMEOUT,
    MAX_TIMEOUT,
    _read_file,
    clamp_timeout,
    dispatch,
    get_tool_schema,
)


@pytest.fixture
def tmp_base(tmp_path):
    """Provide a temporary base directory."""
    return str(tmp_path)


# ---------- Test 1: Allowed command runs ----------


def test_allowed_command_runs(tmp_base):
    ls_path = _which("ls")
    resolved = {"ls": ls_path}
    result = _run_command(["ls"], tmp_base, resolved)
    # Should succeed without error prefix (empty dir is fine — no output or "(no output)")
    assert not result.startswith("error:")


# ---------- Test 2: Blocked command ----------


def test_blocked_command(tmp_base):
    ls_path = _which("ls")
    resolved = {"ls": ls_path}
    result = _run_command(["rm", "-rf", "/"], tmp_base, resolved)
    assert "error:" in result
    assert "not allowed" in result
    assert "ls" in result  # should list allowed commands


# ---------- Test 3: Path in command[0] rejected ----------


@pytest.mark.parametrize("cmd", ["/usr/bin/ls", "./ls", "../bin/ls"])
def test_path_in_command_rejected(tmp_base, cmd):
    ls_path = _which("ls")
    resolved = {"ls": ls_path}
    result = _run_command([cmd], tmp_base, resolved)
    assert "error:" in result
    assert "bare name" in result


# ---------- Test 4: Path-based bypass blocked ----------


def test_path_bypass_blocked(tmp_base):
    ls_path = _which("ls")
    resolved = {"ls": ls_path}
    result = _run_command(["/tmp/ls"], tmp_base, resolved)
    assert "error:" in result


# ---------- Test 5: Empty command list ----------


def test_empty_command_list(tmp_base):
    result = _run_command([], tmp_base, {"ls": "/bin/ls"})
    assert "error:" in result
    assert "empty" in result


def test_command_list_rejects_non_string_args(tmp_base):
    result = _run_command(["echo", 123], tmp_base, {"echo": "/bin/echo"})
    assert result.startswith('error: "command" must be an array of strings')
    assert "argument 2 is int" in result


# ---------- Test 5b: String command errors are explicit ----------


def test_string_with_shell_chars_requires_array(tmp_base):
    result = _run_command("grep -n pattern file.py | head", tmp_base, {})
    assert result.startswith(
        'error: "command" must be a JSON array of strings, not a single string.'
    )
    assert 'Right: "command": ["grep", "-n", "pattern", "file.py"]' in result
    assert "Each argument must be a separate element in the array." in result


# ---------- Test 5c: Auto-repair from JSON-encoded array ----------


@pytest.mark.parametrize("unrestricted", [False, True])
def test_auto_repair_json_string_runs(tmp_base, unrestricted):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    result = _run_command(
        '["echo", "json-repaired"]',
        tmp_base,
        resolved,
        unrestricted=unrestricted,
    )
    assert "json-repaired" in result
    assert "(auto-corrected:" in result
    assert "JSON-stringified argv array" in result


# ---------- Test 5d: Auto-repair via shlex only in unrestricted mode ----------


@pytest.mark.skipif(sys.platform == "win32", reason="requires /bin/sh")
def test_plain_string_runs_as_shell_in_yolo(tmp_base):
    """Plain string in unrestricted mode executes via shell with repair note."""
    result = _run_command(
        "echo yolo-repaired",
        tmp_base,
        resolved_commands={},
        unrestricted=True,
    )
    assert "yolo-repaired" in result
    assert not result.startswith("error:")
    assert "(auto-corrected:" in result
    assert "run_shell_command semantics" in result


def test_auto_repair_plain_string_sandboxed_auto_splits(tmp_base):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    result = _run_command(
        "echo auto-split-ok",
        tmp_base,
        resolved,
        unrestricted=False,
    )
    assert "auto-split-ok" in result
    assert "(auto-corrected:" in result


# ---------- Test 5e: Auto-repair annotation and error-prefix interaction ----------


def test_auto_repair_annotation_appended_on_error(tmp_base):
    result = _run_command(
        '["rm", "-rf", "/"]',
        tmp_base,
        {},
    )
    assert result.startswith("error:")
    assert "not allowed" in result
    assert result.rstrip().endswith(
        "(auto-corrected: run_command received a JSON-stringified argv array; converted to argv array)"
    )


@pytest.mark.stress
def test_auto_repair_annotation_appended_on_timeout(tmp_base):
    sleep_path = _which("sleep")
    resolved = {"sleep": sleep_path}
    result = _run_command(
        '["sleep", "10"]',
        tmp_base,
        resolved,
        timeout=1,
    )
    assert result.startswith("error: command timed out after 1s")
    assert result.rstrip().endswith(
        "(auto-corrected: run_command received a JSON-stringified argv array; converted to argv array)"
    )


def test_repaired_error_keeps_error_prefix_for_loop_detection(tmp_base):
    ls_path = _which("ls")
    resolved = {"ls": ls_path}
    result = _run_command(
        '["definitely_not_allowed_cmd_xyz"]',
        tmp_base,
        resolved,
    )
    assert result.startswith("error:")
    assert result.rstrip().endswith(
        "(auto-corrected: run_command received a JSON-stringified argv array; converted to argv array)"
    )


# ---------- Test 6: Missing/invalid base_dir ----------


def test_missing_base_dir_reports_error(tmp_path):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    missing_dir = tmp_path / "does-not-exist"
    result = _run_command(["echo", "hi"], str(missing_dir), resolved)
    assert "error: base directory does not exist:" in result


def test_base_dir_not_directory_reports_error(tmp_path):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("x")
    result = _run_command(["echo", "hi"], str(not_a_dir), resolved)
    assert "error: base directory is not a directory:" in result


# ---------- Test 7: Timeout enforcement ----------


@pytest.mark.stress
def test_timeout_enforcement(tmp_base):
    sleep_path = _which("sleep")
    resolved = {"sleep": sleep_path}
    t0 = time.monotonic()
    result = _run_command(["sleep", "10"], tmp_base, resolved, timeout=1)
    elapsed = time.monotonic() - t0
    assert "timed out" in result
    assert elapsed < 5  # should finish well before the 10s sleep


# ---------- Test 8: Timeout clamping ----------


def test_timeout_clamping_high(tmp_base):
    """Timeout of 9999 should be clamped to 120."""
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    # Just verify it doesn't error — the clamping is internal
    result = _run_command(["echo", "hi"], tmp_base, resolved, timeout=9999)
    assert "hi" in result


def test_timeout_clamping_low(tmp_base):
    """Timeout of -5 should be clamped to 1."""
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    result = _run_command(["echo", "hi"], tmp_base, resolved, timeout=-5)
    assert "hi" in result


# ---------- Test 9: Non-zero exit code ----------


def test_nonzero_exit_code(tmp_base):
    bash_path = _which("bash")
    resolved = {"bash": bash_path}
    result = _run_command(["bash", "-c", "exit 42"], tmp_base, resolved)
    assert "Exit code: 42" in result


# ---------- Test 10: No shell injection ----------


def test_no_shell_injection(tmp_base):
    ls_path = _which("ls")
    resolved = {"ls": ls_path}
    # The semicolon should be treated as a literal filename argument, not a separator
    result = _run_command(["ls", "; rm -rf /"], tmp_base, resolved)
    # Should NOT have actually executed rm. The result will be an error from ls
    # about a file not found, which is fine.
    assert "error: command timed out" not in result


# ---------- Test 11: Command not in resolved_commands ----------


def test_command_not_in_resolved(tmp_base):
    ls_path = _which("ls")
    resolved = {"ls": ls_path}
    result = _run_command(["nonexistent_command_xyz"], tmp_base, resolved)
    assert "error:" in result
    assert "not allowed" in result
    assert "ls" in result


# ---------- Test 12: stderr capture ----------


def test_stderr_capture(tmp_base):
    bash_path = _which("bash")
    resolved = {"bash": bash_path}
    result = _run_command(["bash", "-c", "echo stderr_msg >&2"], tmp_base, resolved)
    assert "stderr_msg" in result


# ---------- Test 13: Large output truncation without false timeout ----------


def test_large_output_truncation(tmp_base):
    python_path = _which("python3")
    resolved = {"python3": python_path}
    # Produce ~1MB of output — should be saved to .swival/
    result = _run_command(
        ["python3", "-c", "print('x' * 1_000_000)"],
        tmp_base,
        resolved,
        timeout=30,
    )
    assert ".swival/" in result
    assert "read_file" in result
    assert "timed out" not in result  # should NOT have timed out


# ---------- Test 14: Tool absent when no allowed commands ----------


def test_tool_absent_when_no_commands():
    from swival.tools import TOOLS

    tool_names = [t["function"]["name"] for t in TOOLS]
    assert "run_command" not in tool_names


# ---------- Test 15: Timeout returns partial output ----------


@pytest.mark.stress
def test_timeout_partial_output(tmp_base):
    bash_path = _which("bash")
    resolved = {"bash": bash_path}
    result = _run_command(
        ["bash", "-c", "echo partial_output_marker; sleep 999"],
        tmp_base,
        resolved,
        timeout=2,
    )
    assert "timed out" in result
    assert "partial_output_marker" in result


# ---------- Test 16: Process tree killed on timeout (Unix-only) ----------


@pytest.mark.stress
@pytest.mark.skipif(sys.platform == "win32", reason="Unix-only: process group kill")
def test_process_tree_killed(tmp_base):
    bash_path = _which("bash")
    resolved = {"bash": bash_path}
    result = _run_command(
        [
            "bash",
            "-c",
            "echo PGID:$(ps -o pgid= $$ | tr -d ' '); sleep 999 & echo child_started; sleep 999",
        ],
        tmp_base,
        resolved,
        timeout=2,
    )
    assert "child_started" in result
    match = re.search(r"PGID:(\d+)", result)
    assert match, f"missing PGID in output: {result!r}"
    pgid = int(match.group(1))
    assert process_group_is_gone(pgid)
    assert "timed out" in result


# ---------- Test 17: PATH shadowing blocked ----------


def test_path_shadowing_blocked(tmp_base, tmp_path):
    """A fake ls on PATH should not run when the real ls is pinned."""
    ls_path = _which("ls")
    resolved = {"ls": ls_path}

    # Create a fake ls script in a temp dir
    fake_dir = tmp_path / "fakepath"
    fake_dir.mkdir()
    fake_ls = fake_dir / "ls"
    fake_ls.write_text("#!/bin/sh\necho FAKE_LS_OUTPUT\n")
    fake_ls.chmod(fake_ls.stat().st_mode | stat.S_IEXEC)

    # Prepend fake dir to PATH — should have no effect since path is pinned
    env_backup = os.environ.get("PATH", "")
    os.environ["PATH"] = str(fake_dir) + os.pathsep + env_backup
    try:
        result = _run_command(["ls"], tmp_base, resolved)
    finally:
        os.environ["PATH"] = env_backup

    assert "FAKE_LS_OUTPUT" not in result


# ---------- Test 18: Startup resolution failure ----------


def test_startup_resolution_failure(tmp_path):
    """If --commands=nonexistent_xyz, agent.py should exit with error."""
    env = os.environ.copy()
    env["XDG_CONFIG_HOME"] = str(tmp_path)  # isolate from global config
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "swival.agent",
            "test",
            "--model=dummy-model",
            "--commands=nonexistent_xyz_abc",
        ],
        cwd=str(Path(__file__).parent.parent),
        capture_output=True,
        text=True,
        timeout=10,
        env=env,
    )
    assert result.returncode != 0
    assert "not found on PATH" in result.stderr


# ---------- Test 19: Startup pinning produces absolute paths ----------


def test_startup_pinning_absolute_paths(tmp_path):
    """Startup resolution should produce absolute paths even if PATH has relative entries."""
    rel_bin = tmp_path / "relbin"
    rel_bin.mkdir()
    cmd = rel_bin / "mycmd"
    cmd.write_text("#!/bin/sh\necho hi\n")
    cmd.chmod(cmd.stat().st_mode | stat.S_IEXEC)

    old_cwd = Path.cwd()
    old_path = os.environ.get("PATH", "")
    os.chdir(tmp_path)
    os.environ["PATH"] = f"relbin{os.pathsep}{old_path}"
    try:
        raw = shutil.which("mycmd")
        assert raw is not None
        resolved = Path(raw).resolve()
        assert resolved.is_absolute()
    finally:
        os.chdir(old_cwd)
        os.environ["PATH"] = old_path


# ---------- Test 20: Startup rejects commands inside base_dir ----------


def test_startup_rejects_commands_inside_base_dir(tmp_path):
    """A command whose resolved path is inside base_dir should be rejected."""
    # Create a fake command inside tmp_path (the "base_dir")
    fake_cmd = tmp_path / "mycmd"
    fake_cmd.write_text("#!/bin/sh\necho hello\n")
    fake_cmd.chmod(fake_cmd.stat().st_mode | stat.S_IEXEC)

    # Run agent with base_dir=tmp_path and the fake command on PATH
    env = os.environ.copy()
    env["PATH"] = str(tmp_path) + os.pathsep + env.get("PATH", "")
    env["XDG_CONFIG_HOME"] = str(tmp_path / "xdg")  # isolate from global config

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "swival.agent",
            "test",
            "--model=dummy-model",
            f"--base-dir={tmp_path}",
            "--commands=mycmd",
        ],
        cwd=str(Path(__file__).parent.parent),
        capture_output=True,
        text=True,
        timeout=10,
        env=env,
    )
    assert result.returncode != 0
    assert "Commands inside the workspace" in " ".join(result.stderr.split())


# ---------- Test 21: CLI parsing ----------


def test_cli_parsing_normal():
    """'ls,git,python3' should parse correctly."""
    raw = "ls,git,python3"
    allowed = {c.strip() for c in raw.split(",") if c.strip()}
    assert allowed == {"ls", "git", "python3"}


def test_cli_parsing_normalization():
    """'ls, git,, ' should parse to {'ls', 'git'}."""
    raw = "ls, git,, "
    allowed = {c.strip() for c in raw.split(",") if c.strip()}
    assert allowed == {"ls", "git"}


# ---------- Test: dispatch wiring ----------


def test_dispatch_run_command(tmp_base):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    result = dispatch(
        "run_command",
        {"command": ["echo", "hello_dispatch"]},
        tmp_base,
        resolved_commands=resolved,
    )
    assert "hello_dispatch" in result


# ---------- Test: Small output stays inline ----------


def test_small_output_stays_inline(tmp_base):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    result = _run_command(["echo", "hello"], tmp_base, resolved)
    assert "hello" in result
    assert ".swival/" not in result


# ---------- Test: Large output saved to file ----------


def test_large_output_saved_to_file(tmp_base):
    python_path = _which("python3")
    resolved = {"python3": python_path}
    # Produce ~25KB of output (over the 10KB inline limit)
    result = _run_command(
        ["python3", "-c", "print('A' * 25_000)"],
        tmp_base,
        resolved,
        timeout=30,
    )
    assert ".swival/" in result
    assert result.startswith("Command output too large for context")
    assert "read_file" in result

    # The file should actually exist
    swival_dir = Path(tmp_base) / ".swival"
    assert swival_dir.is_dir()
    files = list(swival_dir.glob("cmd_output_*.txt"))
    assert len(files) == 1
    content = files[0].read_text()
    assert "A" * 100 in content


# ---------- Test: Saved file readable via read_file ----------


def test_saved_file_readable_via_read_file(tmp_base):
    python_path = _which("python3")
    resolved = {"python3": python_path}
    result = _run_command(
        ["python3", "-c", "print('B' * 25_000)"],
        tmp_base,
        resolved,
        timeout=30,
    )
    # Extract the .swival/... path from the summary
    match = re.search(r"(\.swival/cmd_output_\w+\.txt)", result)
    assert match, f"no .swival path found in: {result!r}"
    rel_path = match.group(1)

    # Use _read_file to read it back
    read_result = _read_file(rel_path, tmp_base)
    assert "B" * 100 in read_result
    assert not read_result.startswith("error:")


# ---------- Test: .swival dir created on demand ----------


def test_swival_dir_created(tmp_base):
    swival_dir = Path(tmp_base) / ".swival"
    assert not swival_dir.exists()

    python_path = _which("python3")
    resolved = {"python3": python_path}
    _run_command(
        ["python3", "-c", "print('C' * 25_000)"],
        tmp_base,
        resolved,
        timeout=30,
    )
    assert swival_dir.is_dir()


# ---------- Test: .swival file readable via read_file with line numbers ----------


def test_swival_file_readable_with_line_numbers(tmp_base):
    """read_file on .swival output returns line-numbered content like any other file."""
    from swival.tools import _save_large_output

    lines = [f"line_{i}" for i in range(100)]
    payload = "\n".join(lines)
    summary = _save_large_output(payload, tmp_base)
    match = re.search(r"(\.swival/cmd_output_\w+\.txt)", summary)
    assert match, f"no .swival path found in: {summary!r}"
    rel_path = match.group(1)

    read_result = _read_file(rel_path, tmp_base)
    assert "1: " in read_result
    assert "line_0" in read_result


# ---------- Test: Pagination hint shows next offset ----------


def test_pagination_hint_on_truncation(tmp_base):
    """When read_file truncates, the hint tells the model the next offset."""
    # Create a file large enough to exceed 50KB of numbered output
    line = "A" * 80
    text = "\n".join([line] * 1000)
    (Path(tmp_base) / "big.txt").write_text(text)

    result = _read_file("big.txt", tmp_base)
    assert "more lines, use offset=" in result
    # Extract the suggested offset and use it
    match = re.search(r"use offset=(\d+) to continue", result)
    assert match
    next_offset = int(match.group(1))
    assert next_offset > 1

    # Reading from the suggested offset should return more content
    result2 = _read_file("big.txt", tmp_base, offset=next_offset)
    assert "A" * 80 in result2


# ---------- Test: No pagination hint when file fits ----------


def test_no_pagination_hint_when_complete(tmp_base):
    """When the entire file fits, no pagination hint is shown."""
    (Path(tmp_base) / "small.txt").write_text("hello\nworld\n")
    result = _read_file("small.txt", tmp_base)
    assert "more lines" not in result
    assert "hello" in result
    assert "world" in result


# ---------- Test: .swival paginated read covers full content ----------


def test_swival_paginated_read(tmp_base):
    """A large .swival file can be fully read by following pagination hints."""
    from swival.tools import _save_large_output

    # 200 lines — enough to test pagination with offset/limit
    lines = [f"output_line_{i:04d}" for i in range(200)]
    payload = "\n".join(lines)
    summary = _save_large_output(payload, tmp_base)
    match = re.search(r"(\.swival/cmd_output_\w+\.txt)", summary)
    assert match
    rel_path = match.group(1)

    # Read with a small limit to force pagination
    result1 = _read_file(rel_path, tmp_base, limit=50)
    assert "output_line_0000" in result1
    assert "more lines, use offset=" in result1

    offset_match = re.search(r"use offset=(\d+) to continue", result1)
    assert offset_match
    next_offset = int(offset_match.group(1))

    result2 = _read_file(rel_path, tmp_base, offset=next_offset, limit=50)
    assert f"output_line_{next_offset - 1:04d}" in result2


# ---------- Test: Truncated output says "possibly truncated" not "Full" ----------


def test_truncated_output_label(tmp_base):
    """When output exceeds MAX_FILE_OUTPUT, the summary should not say 'Full output'."""
    from swival.tools import _save_large_output

    # Simulate a truncated save
    summary = _save_large_output("x" * 20_000, tmp_base, was_truncated=True)
    assert "possibly truncated" in summary.lower()
    assert "Full output" not in summary

    # Non-truncated save should say "Full output"
    summary2 = _save_large_output("y" * 20_000, tmp_base, was_truncated=False)
    assert "Full output" in summary2


# ---------- Test: cd to filesystem root is blocked ----------


def test_cd_root_blocked(tmp_base):
    result = _run_command(["cd", "/"], tmp_base, {})
    assert "error:" in result
    assert "filesystem root" in result
    assert tmp_base in result


def test_cd_root_blocked_backslash(tmp_base):
    result = _run_command(["cd", "\\"], tmp_base, {})
    assert "error:" in result
    assert "filesystem root" in result
    assert tmp_base in result


def test_cd_root_blocked_drive(tmp_base):
    result = _run_command(["cd", "C:\\"], tmp_base, {})
    assert "error:" in result
    assert "filesystem root" in result
    assert tmp_base in result


def test_cd_subdir_not_blocked(tmp_base):
    result = _run_command(["cd", "src"], tmp_base, {})
    assert "filesystem root" not in result


def _bg_log_path(result: str, base_dir: str) -> Path:
    m = re.search(r"Log: (\S+)", result)
    assert m, f"missing log path in result: {result!r}"
    rel = m.group(1)
    p = Path(rel)
    return p if p.is_absolute() else Path(base_dir) / rel


def _bg_pid(result: str) -> int:
    m = re.search(r"PID: (\d+)", result)
    assert m, f"missing PID in result: {result!r}"
    return int(m.group(1))


def _wait_for_pid_exit(pid: int, deadline: float = 5.0) -> bool:
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except OSError as e:
            if e.errno == errno.ESRCH:
                return True
        time.sleep(0.05)
    return False


def test_background_returns_pid_and_log(tmp_base):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    result = _run_command(["echo", "hello_bg"], tmp_base, resolved)
    assert "hello_bg" in result

    result = dispatch(
        "run_command",
        {"command": ["echo", "hello_bg"], "background": True},
        tmp_base,
        resolved_commands=resolved,
    )
    assert "Started background process" in result
    pid = _bg_pid(result)
    log_path = _bg_log_path(result, tmp_base)

    assert _wait_for_pid_exit(pid), f"background PID {pid} did not exit"
    # Give the reaper a moment to flush the log file (already closed in parent).
    for _ in range(20):
        if log_path.exists() and log_path.read_text().strip():
            break
        time.sleep(0.05)
    assert log_path.exists(), f"log file missing: {log_path}"
    assert "hello_bg" in log_path.read_text()


def test_background_log_under_swival_bg_dir(tmp_base):
    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    result = dispatch(
        "run_command",
        {"command": ["echo", "x"], "background": True},
        tmp_base,
        resolved_commands=resolved,
    )
    log_path = _bg_log_path(result, tmp_base)
    assert log_path.parent.name == "bg"
    assert log_path.parent.parent.name == ".swival"


def test_background_timeout_ignored(tmp_base):
    """A background sleep returns immediately even with a short timeout."""
    sleep_path = _which("sleep")
    resolved = {"sleep": sleep_path}
    start = time.monotonic()
    result = dispatch(
        "run_command",
        {"command": ["sleep", "30"], "background": True, "timeout": 1},
        tmp_base,
        resolved_commands=resolved,
    )
    elapsed = time.monotonic() - start
    assert elapsed < 2.0, f"background launch took too long: {elapsed:.2f}s"
    assert "Started background process" in result
    pid = _bg_pid(result)
    # Kill the still-running sleep so we don't leak it.
    try:
        os.kill(pid, 9)
    except OSError:
        pass


def test_background_blocked_command_still_rejected(tmp_base):
    """Background flag does not bypass the command allowlist."""
    result = dispatch(
        "run_command",
        {"command": ["nonexistent_blocked_cmd"], "background": True},
        tmp_base,
        resolved_commands={},
    )
    assert result.startswith("error:")
    assert "not allowed" in result


def test_background_capacity_falls_back_to_foreground(tmp_base, monkeypatch):
    """When the background slot cap is hit, the flag is ignored and we run in foreground."""
    from swival import tools as _tools

    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    monkeypatch.setattr(_tools, "MAX_BACKGROUND_PROCESSES", 0)

    result = dispatch(
        "run_command",
        {"command": ["echo", "cap_fallback_ok"], "background": True},
        tmp_base,
        resolved_commands=resolved,
    )
    assert "cap_fallback_ok" in result
    assert "Started background process" not in result
    assert "background slot limit reached" in result
    assert "ran in foreground" in result


def test_background_capacity_does_not_register_new_pid(tmp_base, monkeypatch):
    """A capped call must not push a new entry into the background registry."""
    from swival import tools as _tools

    echo_path = _which("echo")
    resolved = {"echo": echo_path}
    monkeypatch.setattr(_tools, "MAX_BACKGROUND_PROCESSES", 0)

    before = _tools._bg_slots_in_use()
    dispatch(
        "run_command",
        {"command": ["echo", "x"], "background": True},
        tmp_base,
        resolved_commands=resolved,
    )
    assert _tools._bg_slots_in_use() == before


def test_background_under_cap_still_runs_in_background(tmp_base, monkeypatch):
    """With headroom in the cap, background launches still detach normally."""
    from swival import tools as _tools

    sleep_path = _which("sleep")
    resolved = {"sleep": sleep_path}
    monkeypatch.setattr(_tools, "MAX_BACKGROUND_PROCESSES", 4)

    result = dispatch(
        "run_command",
        {"command": ["sleep", "30"], "background": True},
        tmp_base,
        resolved_commands=resolved,
    )
    assert "Started background process" in result
    assert "background slot limit reached" not in result
    pid = _bg_pid(result)
    try:
        os.kill(pid, 9)
    except OSError:
        pass


def test_background_popen_failure_cleans_up_log(tmp_base):
    """If Popen raises, the empty log file is not left behind in .swival/bg/."""
    bogus = Path(tmp_base) / "not_a_real_binary_xyz"
    resolved = {"missing": str(bogus)}
    result = _run_command(["missing"], tmp_base, resolved, unrestricted=False)
    assert result.startswith("error:")
    bg_dir = Path(tmp_base) / ".swival" / "bg"
    assert not bg_dir.exists() or not any(bg_dir.iterdir()), (
        f"foreground failure should not have created any bg log files; found: "
        f"{list(bg_dir.iterdir()) if bg_dir.exists() else []}"
    )

    result = dispatch(
        "run_command",
        {"command": ["missing"], "background": True},
        tmp_base,
        resolved_commands=resolved,
    )
    assert result.startswith("error:")
    if bg_dir.exists():
        leftovers = list(bg_dir.iterdir())
        assert not leftovers, f"orphan bg log files after Popen failure: {leftovers}"


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, DEFAULT_TIMEOUT),
        ("soon", DEFAULT_TIMEOUT),
        ("90", 90),
        (0, 1),
        (3600, 3600),
        (MAX_TIMEOUT + 1, MAX_TIMEOUT),
    ],
)
def test_clamp_timeout(value, expected):
    assert clamp_timeout(value) == expected


@pytest.mark.parametrize("name", ["run_command", "run_shell_command", "run_python"])
def test_timeout_schema_states_the_ceiling(name):
    description = get_tool_schema(name)["properties"]["timeout"]["description"]
    assert f"(1-{MAX_TIMEOUT})" in description


_LONG_JOB_CALLS = {
    "run_command": {"command": ["long-job", "--all"]},
    "run_shell_command": {"command": "./long-job --all"},
    "run_python": {"code": "# long-job"},
}


def _dispatch_long_job(name, base_dir, **args):
    return dispatch(
        name,
        {**_LONG_JOB_CALLS[name], **args},
        base_dir,
        resolved_commands={"long-job": "/opt/fake/long-job"},
        commands_unrestricted=name != "run_command",
        shell_allowed=True,
    )


@pytest.mark.parametrize("name", list(_LONG_JOB_CALLS))
def test_long_job_finishes_in_one_wait(tmp_base, fake_long_job, name):
    jobs, killed = fake_long_job
    result = _dispatch_long_job(name, tmp_base, timeout=3600)
    assert "all checks passed" in result
    assert not result.startswith("error:")
    assert [job.waits for job in jobs] == [[3600]]
    assert killed == []


@pytest.mark.parametrize("name", list(_LONG_JOB_CALLS))
@pytest.mark.parametrize(
    "requested, applied", [(None, DEFAULT_TIMEOUT), (99999, MAX_TIMEOUT)]
)
def test_long_job_gets_the_clamped_timeout(
    tmp_base, fake_long_job, name, requested, applied
):
    jobs, _ = fake_long_job
    args = {} if requested is None else {"timeout": requested}
    _dispatch_long_job(name, tmp_base, **args)
    assert [job.waits for job in jobs] == [[applied]]


@pytest.mark.parametrize("name", list(_LONG_JOB_CALLS))
def test_long_job_is_stopped_at_the_old_ceiling(tmp_base, fake_long_job, name):
    jobs, killed = fake_long_job
    result = _dispatch_long_job(name, tmp_base, timeout=240)
    assert result.startswith("error: command timed out after 240s")
    assert killed == jobs


def test_long_wait_needs_no_model_request_while_it_runs(
    tmp_path, monkeypatch, fake_long_job
):
    from swival import Session, agent

    jobs, _ = fake_long_job
    wait = make_tool_call(
        "run_shell_command",
        json.dumps({"command": "./long-job --all", "timeout": 3600}),
    )
    llm = ScriptedLLM([make_message(tool_calls=[wait])])
    monkeypatch.setattr(agent, "call_llm", llm)
    monkeypatch.setattr(agent, "discover_model", lambda *a: ("test-model", None))

    result = Session(base_dir=str(tmp_path), commands="all", history=False).run(
        "Run the full check suite."
    )

    assert llm.calls == 2
    assert [job.waits for job in jobs] == [[3600]]
    tool_results = [m["content"] for m in result.messages if m.get("role") == "tool"]
    assert len(tool_results) == 1
    assert "all checks passed" in tool_results[0]


def _group_leader(name: str):
    if name == "run_command":
        return ["sh", "-c", GROUP_LEADER_SCRIPT]
    return GROUP_LEADER_SCRIPT


@pytest.mark.skipif(sys.platform == "win32", reason="Unix-only: process groups")
@pytest.mark.parametrize("name", ["run_command", "run_shell_command"])
def test_cancel_stops_command_and_its_children(tmp_base, name):
    cancel = threading.Event()
    pgids: list[int | None] = []

    def cancel_when_started():
        pgids.append(read_pgid(tmp_base))
        cancel.set()

    threading.Thread(target=cancel_when_started, daemon=True).start()
    started = time.monotonic()
    result = dispatch(
        name,
        {"command": _group_leader(name), "timeout": 5},
        tmp_base,
        commands_unrestricted=True,
        shell_allowed=True,
        cancel_flag=cancel,
    )

    assert time.monotonic() - started < 4
    assert result.startswith("error: cancelled before the program finished")
    assert pgids and pgids[0] is not None
    assert process_group_is_gone(pgids[0])


@pytest.mark.skipif(sys.platform == "win32", reason="Unix-only: process groups")
def test_interrupt_stops_command_and_its_children(tmp_base):
    from swival.tools import _run_shell_command

    interrupt_once_started(tmp_base)
    with pytest.raises(KeyboardInterrupt):
        _run_shell_command(GROUP_LEADER_SCRIPT, tmp_base, 60)

    assert process_group_is_gone(read_pgid(tmp_base))


@pytest.mark.skipif(sys.platform == "win32", reason="Unix-only: process groups")
def test_interrupt_while_draining_output_stops_leftover_children(tmp_base, monkeypatch):
    """The shell exits at once, but its background child keeps the output pipe open while Swival drains it."""
    from swival import tools

    class InterruptedJoin(threading.Thread):
        def join(self, timeout=None):
            raise KeyboardInterrupt

    fake_threading = types.SimpleNamespace(**vars(threading))
    fake_threading.Thread = InterruptedJoin
    monkeypatch.setattr(tools, "threading", fake_threading)

    with pytest.raises(KeyboardInterrupt):
        tools._run_shell_command("echo $$ > pgid; sleep 30 &", tmp_base, 60)

    assert process_group_is_gone(read_pgid(tmp_base))


def test_scaled_timeouts_reach_clamp_and_schemas(scaled_timeouts):
    scaled_timeouts(maximum=2, default=1)
    assert clamp_timeout(None) == 1
    assert clamp_timeout(99999) == 2
    for name in ("run_command", "run_shell_command", "run_python"):
        timeout = get_tool_schema(name)["properties"]["timeout"]
        assert timeout["default"] == 1
        assert "(1-2). Defaults to 1." in timeout["description"]


@pytest.mark.parametrize("maximum, default", [(10, 0), (10, 11)])
def test_scaled_timeouts_reject_bad_limits(scaled_timeouts, maximum, default):
    with pytest.raises(ValueError):
        scaled_timeouts(maximum=maximum, default=default)


@pytest.mark.skipif(sys.platform == "win32", reason="Unix-only: process groups")
def test_unattended_server_costs_its_whole_timeout(
    tmp_path, monkeypatch, scaled_timeouts
):
    """Nobody can cancel a one-shot run, so a server left in the foreground holds it for the whole timeout."""
    from swival import Session, agent

    scaled_timeouts(maximum=1, default=1)
    server = make_tool_call(
        "run_shell_command",
        json.dumps({"command": GROUP_LEADER_SCRIPT, "timeout": 99999}),
    )
    llm = ScriptedLLM([make_message(tool_calls=[server])])
    monkeypatch.setattr(agent, "call_llm", llm)
    monkeypatch.setattr(agent, "discover_model", lambda *a: ("test-model", None))

    result = Session(base_dir=str(tmp_path), commands="all", history=False).run(
        "Start the dev server.", report=True
    )

    tool_results = [m["content"] for m in result.messages if m.get("role") == "tool"]
    assert tool_results[0].startswith("error: command timed out after 1s")
    (event,) = [e for e in result.report["timeline"] if e["type"] == "tool_call"]
    assert 1 <= event["duration_s"] < 3
    assert "exit_code" not in event
    assert process_group_is_gone(read_pgid(str(tmp_path)))


def _dispatch_with_meta(name, args, base_dir, **kwargs):
    meta: dict = {}
    result = dispatch(
        name,
        args,
        base_dir,
        commands_unrestricted=True,
        shell_allowed=True,
        tool_meta=meta,
        **kwargs,
    )
    return result, meta


_EXIT_3 = {
    "run_command": {"command": [sys.executable, "-c", "raise SystemExit(3)"]},
    "run_shell_command": {"command": "exit 3"},
    "run_python": {"code": "raise SystemExit(3)"},
}


@pytest.mark.parametrize("name", list(_EXIT_3))
def test_exit_code_is_kept_apart_from_the_text(tmp_base, name):
    result, meta = _dispatch_with_meta(name, _EXIT_3[name], tmp_base)
    assert result.startswith("Exit code: 3")
    assert meta == {"_swival_exit_code": 3}


def test_printed_status_does_not_change_the_code(tmp_base):
    result, meta = _dispatch_with_meta(
        "run_command",
        {"command": [sys.executable, "-c", "print('Exit code: 1')"]},
        tmp_base,
    )
    assert result.startswith("Exit code: 1")
    assert meta == {"_swival_exit_code": 0}


def test_spilled_output_keeps_the_code(tmp_base):
    code = "print('x' * 20_000); raise SystemExit(4)"
    result, meta = _dispatch_with_meta(
        "run_command", {"command": [sys.executable, "-c", code]}, tmp_base
    )
    assert "too large for context" in result
    assert meta == {"_swival_exit_code": 4}


@pytest.mark.parametrize(
    "name, args",
    [
        ("run_command", {"command": ["swival-no-such-program"]}),
        ("run_shell_command", {"command": "true", "background": True}),
    ],
)
def test_no_code_when_nothing_exited(tmp_base, name, args):
    result, meta = _dispatch_with_meta(name, args, tmp_base)
    assert result.startswith(("error:", "Started background process"))
    assert meta == {}


def test_no_code_when_swival_stops_the_command(tmp_base):
    cancel = threading.Event()
    cancel.set()
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
    result, meta = _dispatch_with_meta(
        "run_command", {"command": sleeper}, tmp_base, cancel_flag=cancel
    )
    assert result.startswith("error: cancelled")
    assert meta == {}


def test_no_code_after_a_timeout(tmp_base, fake_long_job):
    result, meta = _dispatch_with_meta(
        "run_shell_command", {"command": "./long-job", "timeout": 240}, tmp_base
    )
    assert result.startswith("error: command timed out")
    assert meta == {}


def test_failing_command_is_shown_as_a_result(tmp_base, monkeypatch):
    from contextlib import nullcontext

    from swival import agent, fmt
    from swival.thinking import ThinkingState

    shown = []
    monkeypatch.setattr(fmt, "command_spinner", lambda *a, **k: nullcontext())
    monkeypatch.setattr(fmt, "tool_call", lambda *a: None)
    monkeypatch.setattr(fmt, "tool_result", lambda *a: shown.append("result"))
    monkeypatch.setattr(fmt, "tool_error", lambda *a: shown.append("error"))
    call = make_tool_call("run_shell_command", json.dumps({"command": "exit 1"}))

    msg, meta = agent.handle_tool_call(
        call,
        tmp_base,
        ThinkingState(),
        True,
        commands_unrestricted=True,
        shell_allowed=True,
    )

    assert shown == ["result"]
    assert meta["succeeded"] is True
    assert msg["_swival_exit_code"] == 1


def test_failing_checks_are_not_tool_errors(tmp_path, monkeypatch):
    """Four checks that each exit with 1, as in the trace the plan studied.

    Three more checks follow, one per turn, with the same result text.
    The model would get a STOP if a nonzero exit counted as a tool error.
    """
    from swival import Session, agent
    from swival.a2a_types import EVENT_TOOL_ERROR, EVENT_TOOL_FINISH

    for program in ("grep", "test", "cmp"):
        _which(program)
    (tmp_path / "a.txt").write_text("a\n")
    (tmp_path / "b.txt").write_text("b\n")
    checks = [
        ["grep", "-q", "needle", "a.txt"],
        ["test", "-f", "missing.txt"],
        ["cmp", "-s", "a.txt", "b.txt"],
        [sys.executable, "-c", "raise SystemExit(1)"],
    ]

    def calls(argvs, prefix):
        return [
            make_tool_call("run_command", json.dumps({"command": argv}), f"{prefix}{i}")
            for i, argv in enumerate(argvs)
        ]

    more = [["test", "-f", f"missing{i}.txt"] for i in range(3)]
    llm = ScriptedLLM(
        [make_message(tool_calls=calls(checks, "check"))]
        + [
            make_message(tool_calls=calls([argv], f"more{i}-"))
            for i, argv in enumerate(more)
        ]
    )
    monkeypatch.setattr(agent, "call_llm", llm)
    monkeypatch.setattr(agent, "discover_model", lambda *a: ("test-model", None))
    session = Session(
        base_dir=str(tmp_path),
        commands="all",
        history=False,
        trace_dir=str(tmp_path / "traces"),
    )
    events = []
    session.event_callback = lambda kind, data: events.append(kind)

    result = session.run("Verify the signatures.", report=True)

    tool_results = [m["content"] for m in result.messages if m.get("role") == "tool"]
    assert len(tool_results) == 7
    assert all(text.startswith("Exit code: 1") for text in tool_results)
    nudges = [m["content"] for m in result.messages if m.get("role") == "user"][1:]
    assert not any("STOP" in text or "IMPORTANT" in text for text in nudges)
    assert events.count(EVENT_TOOL_FINISH) == 7
    assert EVENT_TOOL_ERROR not in events

    timeline = result.report["timeline"]
    tool_events = [e for e in timeline if e["type"] == "tool_call"]
    assert [(e["succeeded"], e["exit_code"]) for e in tool_events] == [(True, 1)] * 7
    stats = result.report["stats"]
    assert stats["tool_calls_by_name"]["run_command"] == {"succeeded": 7, "failed": 0}
    assert stats["guardrail_interventions"] == 0

    (trace,) = (tmp_path / "traces").glob("*.jsonl")
    lines = [json.loads(line) for line in trace.read_text().splitlines()]
    results = {
        ln["uuid"]: ln["message"]["content"][0]
        for ln in lines
        if ln.get("toolUseResult") is not None and ln["type"] == "user"
    }
    sides = [ln for ln in lines if ln.get("isSidechain")]
    assert len(results) == 7
    assert not any(block["is_error"] for block in results.values())
    assert sorted(side["parentUuid"] for side in sides) == sorted(results)
    assert all(json.loads(side["content"]) == {"exitCode": 1} for side in sides)


@pytest.fixture
def applet_dir(tmp_path):
    """A program that prints its own name, and a link to it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    multicall = bin_dir / "multicall"
    multicall.write_text('#!/bin/sh\necho "invoked as ${0##*/}: $*"\n')
    multicall.chmod(0o755)
    (bin_dir / "applet").symlink_to("multicall")
    return bin_dir


@pytest.mark.parametrize("form", ["path_lookup", "relative", "absolute"])
def test_unrestricted_keeps_the_symlink_name(tmp_path, applet_dir, monkeypatch, form):
    monkeypatch.setenv("PATH", f"{applet_dir}{os.pathsep}{os.environ['PATH']}")
    program = {
        "path_lookup": "applet",
        "relative": "./bin/applet",
        "absolute": str(applet_dir / "applet"),
    }[form]
    result = _run_command(
        [program, "x"], str(tmp_path), resolved_commands={}, unrestricted=True
    )
    assert result.strip() == "invoked as applet: x"


def test_unrestricted_relative_path_entry(tmp_path, applet_dir, monkeypatch):
    """A relative PATH entry is looked up from our own directory, not base_dir."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", f"bin{os.pathsep}{os.environ['PATH']}")
    result = _run_command(
        ["applet", "x"], str(workspace), resolved_commands={}, unrestricted=True
    )
    assert result.strip() == "invoked as applet: x"
