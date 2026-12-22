import os
import sys

import pytest

from swival import _env
from swival.agent import resolve_commands
from swival.report import ConfigError
from swival.tools import _run_argv_command, _run_shell_command


def _write_tool(path, text):
    path.write_text(f"#!/bin/sh\necho {text}\n")
    path.chmod(0o755)


@pytest.fixture
def homebrew_path(tmp_path, monkeypatch):
    prefix = tmp_path / "libexec"
    own_bin = prefix / "bin"
    user_bin = tmp_path / "user-bin"
    own_bin.mkdir(parents=True)
    user_bin.mkdir()
    _write_tool(own_bin / "demo-tool", "BUNDLED")
    _write_tool(user_bin / "demo-tool", "USER")

    monkeypatch.setattr(_env.sys, "prefix", str(prefix))
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.setenv("PATH", os.pathsep.join([str(own_bin), str(user_bin)]))
    return user_bin / "demo-tool"


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX shell scripts")
def test_unrestricted_argv_uses_sanitized_child_path(tmp_path, homebrew_path):
    result = _run_argv_command(
        ["demo-tool"],
        str(tmp_path),
        {},
        unrestricted=True,
    )

    assert "USER" in result
    assert "BUNDLED" not in result


@pytest.mark.skipif(sys.platform == "win32", reason="uses /bin/sh and POSIX scripts")
def test_shell_command_uses_sanitized_child_path(tmp_path, homebrew_path):
    result = _run_shell_command("demo-tool", str(tmp_path), timeout=30)

    assert "USER" in result
    assert "BUNDLED" not in result


@pytest.mark.skipif(sys.platform == "win32", reason="uses POSIX shell scripts")
def test_resolve_commands_uses_sanitized_child_path(tmp_path, homebrew_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    resolved = resolve_commands(["demo-tool"], str(workspace))

    assert resolved["demo-tool"] == str(homebrew_path.resolve())


@pytest.mark.skipif(sys.platform == "win32", reason="uses symlinks")
class TestResolveCommandsSymlinks:
    @pytest.fixture
    def layout(self, tmp_path, monkeypatch):
        workspace = tmp_path / "workspace"
        user_bin = tmp_path / "bin"
        for directory in (workspace, user_bin):
            directory.mkdir()
        real = tmp_path / "multicall"
        real.write_text('#!/bin/sh\nbasename "$0"\n')
        real.chmod(0o755)
        monkeypatch.setenv("PATH", f"{user_bin}{os.pathsep}/usr/bin:/bin")
        return workspace, user_bin, real

    def test_symlink_keeps_its_own_name(self, layout):
        workspace, user_bin, real = layout
        (user_bin / "applet").symlink_to(real)
        resolved = resolve_commands(["applet"], str(workspace))
        assert resolved["applet"] == str(user_bin / "applet")
        result = _run_argv_command(["applet"], str(workspace), resolved)
        assert result.strip() == "applet"

    def test_link_the_model_could_change_is_never_used(self, layout):
        workspace, user_bin, real = layout
        (workspace / "applet").symlink_to(real)
        (user_bin / "applet").symlink_to(workspace / "applet")
        resolved = resolve_commands(["applet"], str(workspace))
        assert resolved["applet"] == str(real)

    def test_directory_link_into_the_workspace(self, layout, monkeypatch):
        workspace, user_bin, real = layout
        (workspace / "tools").mkdir()
        (workspace / "tools" / "applet").symlink_to(real)
        linked = user_bin / "tools"
        linked.symlink_to(workspace / "tools")
        monkeypatch.setenv("PATH", f"{linked}{os.pathsep}/usr/bin:/bin")
        resolved = resolve_commands(["applet"], str(workspace))
        assert resolved["applet"] == str(real)

    def test_directory_link_inside_the_workspace_on_the_way(self, layout, monkeypatch):
        workspace, user_bin, real = layout
        outside = user_bin.parent / "outside"
        outside.mkdir()
        (outside / "applet").symlink_to(real)
        (workspace / "tools").symlink_to(outside)
        linked = user_bin / "tools"
        linked.symlink_to(os.path.join("..", "workspace", "tools"))
        monkeypatch.setenv("PATH", f"{linked}{os.pathsep}/usr/bin:/bin")
        resolved = resolve_commands(["applet"], str(workspace))
        assert resolved["applet"] == str(real)

    def test_workspace_reached_with_another_letter_case(self, layout, monkeypatch):
        workspace, _user_bin, real = layout
        other_case = workspace.parent / "WORKSPACE"
        if not other_case.exists():
            pytest.skip("case-sensitive file system")
        (workspace / "applet").symlink_to(real)
        monkeypatch.setenv("PATH", f"{other_case}{os.pathsep}/usr/bin:/bin")
        resolved = resolve_commands(["applet"], str(workspace))
        assert resolved["applet"] == str(real)

    def test_link_in_another_writable_directory(self, layout):
        from swival.session import Session

        workspace, user_bin, real = layout
        (user_bin / "applet").symlink_to(real)
        session = Session(
            base_dir=str(workspace),
            commands=["applet"],
            allowed_dirs=[str(user_bin)],
            provider="generic",
            model="m",
            base_url="http://127.0.0.1:1/v1",
            history=False,
        )
        with session:
            session._setup()
            assert session._resolved_commands["applet"] == str(real)

    @pytest.mark.parametrize("unrestricted", [False, True])
    def test_network_jail_gets_the_real_program(self, layout, unrestricted):
        workspace, user_bin, real = layout
        (user_bin / "applet").symlink_to(real)
        resolved = {"applet": str(user_bin / "applet")}
        result = _run_argv_command(
            ["applet"],
            str(workspace),
            resolved,
            unrestricted=unrestricted,
            net_jail=["/bin/echo"],
        )
        assert result.strip() == str(real)

    def test_program_inside_the_workspace_is_refused(self, layout):
        workspace, user_bin, _real = layout
        inside = workspace / "applet"
        inside.write_text("#!/bin/sh\n")
        inside.chmod(0o755)
        (user_bin / "applet").symlink_to(inside)
        with pytest.raises(ConfigError, match="inside base directory"):
            resolve_commands(["applet"], str(workspace))
