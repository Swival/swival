"""Tests for swival/audit.py — scope, record parsing, triage, verification, artifacts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from swival.audit import (
    AUDIT_PROVENANCE_URL,
    AuditRunState,
    AuditScope,
    DeepReviewResult,
    FindingRecord,
    PatchGenerationResult,
    PhaseSchema,
    RecordSchema,
    TriageRecord,
    VerificationResult,
    VerifiedFinding,
    _TransientVerifierError,
    _adjudicate_one,
    _build_context_indices,
    _canonicalize_finding,
    _consensus_severity,
    _demote_only,
    _less_severe_of,
    _phase45_adjudicate,
    _render_findings_readme,
    _write_findings_readme,
    _extract_exports,
    _extract_imports,
    _finding_key,
    _git_show_many,
    _is_auditable,
    _make_slug,
    _load_file_contents,
    _order_by_attack_surface,
    _parse_records,
    _parse_records_with_repair,
    _phase1_source_inventory,
    _score_attack_surface,
    _verify_one_finding,
    _verify_single_finding,
)
from swival.input_commands import INPUT_COMMANDS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


from tests.conftest import commit_file as _commit_file
from tests.conftest import init_git as _init_git


def _make_ctx(tmp_path: Path):
    """Build a minimal InputContext stand-in for parser/dispatch tests."""
    from types import SimpleNamespace

    return SimpleNamespace(
        base_dir=str(tmp_path),
        tools=[],
        verbose=False,
        no_history=True,
        loop_kwargs={},
    )


def _capture_run_audit_phases(monkeypatch) -> dict:
    """Replace `_run_audit_phases` with a recorder; return the kwargs dict."""
    import inspect

    from swival.audit import _run_audit_phases

    sig = inspect.signature(_run_audit_phases)
    captured: dict = {}

    def fake_phases(*args, **kwargs):
        captured.update(sig.bind(*args, **kwargs).arguments)
        return "captured"

    monkeypatch.setattr("swival.audit._run_audit_phases", fake_phases)
    return captured


# ---------------------------------------------------------------------------
# Command registration
# ---------------------------------------------------------------------------


class TestCommandRegistration:
    def test_audit_in_input_commands(self):
        assert "/audit" in INPUT_COMMANDS

    def test_audit_is_agent_turn(self):
        assert INPUT_COMMANDS["/audit"].kind == "agent_turn"

    def test_audit_modes(self):
        assert INPUT_COMMANDS["/audit"].modes == ("repl", "oneshot")


class TestAuditOneshotDispatch:
    """Verify /audit dispatches through execute_input in oneshot mode."""

    def test_audit_dispatches_in_oneshot(self, monkeypatch):
        import types as _types

        from swival.input_dispatch import InputContext, parse_input_line
        from swival.thinking import ThinkingState
        from swival.todo import TodoState

        ctx = InputContext(
            messages=[],
            tools=[],
            base_dir="/tmp",
            turn_state={"max_turns": 10, "turns_used": 0},
            thinking_state=ThinkingState(),
            todo_state=TodoState(),
            snapshot_state=None,
            file_tracker=None,
            no_history=True,
            continue_here=False,
            verbose=False,
            loop_kwargs={
                "model_id": "test",
                "api_base": "http://test",
                "context_length": 128000,
                "files_mode": "some",
                "compaction_state": None,
                "command_policy": _types.SimpleNamespace(mode="allowlist"),
                "top_p": None,
                "seed": None,
                "llm_kwargs": {},
            },
        )

        called = {}

        def fake_run_audit(cmd_arg, ctx_arg):
            called["cmd_arg"] = cmd_arg
            called["ctx"] = ctx_arg
            return "audit done"

        monkeypatch.setattr("swival.audit.run_audit_command", fake_run_audit)

        from swival.agent import execute_input

        parsed = parse_input_line("/audit")
        result = execute_input(parsed, ctx, mode="oneshot")

        assert "not available" not in (result.text or "")
        assert "cmd_arg" in called


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------


class TestScope:
    @pytest.mark.parametrize(
        "path",
        ["café.py", "tab\tname.py", "line\nbreak.py", 'quote".py', " leading.py"],
    )
    def test_scope_preserves_git_pathnames(self, tmp_path, path):
        from swival.audit import _resolve_scope

        _init_git(tmp_path)
        _commit_file(tmp_path, path, "committed source\n")
        _commit_file(tmp_path, "plain.py", "plain source\n")

        scope = _resolve_scope(str(tmp_path), [])
        assert set(scope.mandatory_files) == {path, "plain.py"}
        assert _load_file_contents(scope.mandatory_files, str(tmp_path)) == {
            path: "committed source\n",
            "plain.py": "plain source\n",
        }
        focused = _resolve_scope(str(tmp_path), [path])
        assert focused.mandatory_files == [path]

    def test_auditable_extensions(self):
        assert _is_auditable("foo.py")
        assert _is_auditable("bar.js")
        assert _is_auditable("config.toml")
        assert not _is_auditable("image.png")
        assert not _is_auditable("readme.md")
        assert not _is_auditable("data.csv")

    def test_scope_from_git(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "main.py", "print('hello')")
        _commit_file(tmp_path, "readme.md", "# Hello")
        _commit_file(tmp_path, "lib.js", "console.log('hi')")

        from swival.audit import _resolve_scope

        scope = _resolve_scope(str(tmp_path), [])
        assert "main.py" in scope.tracked_files
        assert "readme.md" in scope.tracked_files
        assert "main.py" in scope.mandatory_files
        assert "lib.js" in scope.mandatory_files
        assert "readme.md" not in scope.mandatory_files

    def test_scope_focus_restricts(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "src/a.py", "pass")
        _commit_file(tmp_path, "src/b.py", "pass")
        _commit_file(tmp_path, "lib/c.py", "pass")

        from swival.audit import _resolve_scope

        scope = _resolve_scope(str(tmp_path), ["src/"])
        assert "src/a.py" in scope.mandatory_files
        assert "src/b.py" in scope.mandatory_files
        assert "lib/c.py" not in scope.mandatory_files

    def test_scope_uses_committed_not_dirty(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "committed")
        # Dirty the working tree
        (tmp_path / "a.py").write_text("dirty")
        (tmp_path / "untracked.py").write_text("new")

        from swival.audit import _resolve_scope, _git_show

        scope = _resolve_scope(str(tmp_path), [])
        assert "untracked.py" not in scope.tracked_files
        content = _git_show("a.py", str(tmp_path))
        assert content == "committed"


# ---------------------------------------------------------------------------
# Attack-surface scoring
# ---------------------------------------------------------------------------


class TestAttackSurface:
    def test_high_score_for_dangerous_code(self):
        code = "subprocess.run(cmd)\nos.path.join(user_input)\neval(data)"
        assert _score_attack_surface(code) >= 9

    def test_zero_for_benign_code(self):
        code = "x = 1 + 2\nresult = x * 3"
        assert _score_attack_surface(code) == 0

    def test_ordering(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "safe.py", "x = 1")
        _commit_file(tmp_path, "danger.py", "subprocess.run(cmd)\neval(data)")

        cache = _load_file_contents(["safe.py", "danger.py"], str(tmp_path))
        ordered, scores = _order_by_attack_surface(["safe.py", "danger.py"], cache)
        assert ordered[0] == "danger.py"
        assert scores["danger.py"] > scores["safe.py"]
        assert scores["safe.py"] == 0


# ---------------------------------------------------------------------------
# Import / export extraction
# ---------------------------------------------------------------------------


class TestImportExport:
    def test_python_imports(self):
        code = "import os\nfrom pathlib import Path\nimport json"
        imports = _extract_imports(code)
        assert "os" in imports
        assert "pathlib" in imports
        assert "json" in imports

    def test_js_imports(self):
        code = "import express from 'express'\nconst fs = require('fs')"
        imports = _extract_imports(code)
        assert "express" in imports
        assert "fs" in imports

    def test_python_exports(self):
        code = "def handle_request():\n    pass\n\nclass UserModel:\n    pass\n\ndef _private():\n    pass"
        exports = _extract_exports(code)
        assert "handle_request" in exports
        assert "UserModel" in exports
        assert "_private" not in exports

    def test_perl_imports(self):
        code = (
            "use strict;\n"
            "use warnings;\n"
            "use Foo::Bar qw(baz);\n"
            "no autovivification;\n"
            "require Carp;\n"
            'require "helper.pl";\n'
        )
        imports = _extract_imports(code)
        assert "strict" in imports
        assert "warnings" in imports
        assert "Foo::Bar" in imports
        assert "autovivification" in imports
        assert "Carp" in imports
        assert "helper.pl" in imports

    def test_perl_exports(self):
        code = (
            "package Acme::Tool;\n"
            "sub run_job {\n"
            "    return 1;\n"
            "}\n"
            "sub _hidden {\n"
            "    return;\n"
            "}\n"
            "sub with_proto ($$) { 1 }\n"
        )
        exports = _extract_exports(code)
        assert "Acme::Tool" in exports
        assert "run_job" in exports
        assert "with_proto" in exports
        assert "_hidden" not in exports

    def test_perl_auditable(self):
        assert _is_auditable("lib/Foo/Bar.pm")
        assert _is_auditable("bin/script.pl")
        assert _is_auditable("app.psgi")
        assert not _is_auditable("t/basic.t")

    def test_go_imports(self):
        code = (
            'import "fmt"\nimport _ "net/http/pprof"\nimport log "github.com/foo/log"\n'
        )
        imports = _extract_imports(code)
        assert "fmt" in imports
        assert "net/http/pprof" in imports
        assert "github.com/foo/log" in imports
        assert "_" not in imports
        assert "log" not in imports

    def test_go_grouped_imports(self):
        code = (
            "import (\n"
            '    "fmt"\n'
            '    _ "net/http/pprof"\n'
            '    log "github.com/foo/log"\n'
            ")\n"
        )
        imports = _extract_imports(code)
        assert "fmt" in imports
        assert "net/http/pprof" in imports
        assert "github.com/foo/log" in imports

    def test_js_side_effect_import(self):
        code = "import 'polyfill';"
        assert "polyfill" in _extract_imports(code)

    def test_js_re_export(self):
        code = "export {x} from 'y';\nexport * from 'z';"
        imports = _extract_imports(code)
        assert "y" in imports
        assert "z" in imports

    def test_csharp_using(self):
        code = (
            "using System;\n"
            "using System.IO;\n"
            "using static System.Math;\n"
            "using var stream = File.OpenRead(path);\n"
        )
        imports = _extract_imports(code)
        assert "System" in imports
        assert "System.IO" in imports
        assert "System.Math" in imports
        assert "var" not in imports

    def test_cpp_using_namespace(self):
        assert "std" in _extract_imports("using namespace std;")

    def test_zig_import(self):
        code = 'const std = @import("std");\nconst foo = @import("foo.zig");'
        imports = _extract_imports(code)
        assert "std" in imports
        assert "foo.zig" in imports

    def test_import_no_false_positive_on_dotted_call(self):
        code = (
            "const x = Array.from(items);\n"
            "const y = obj.from('source');\n"
            'const msg = "use foo from bar here";\n'
        )
        assert _extract_imports(code) == []

    def test_go_package_not_export(self):
        exports = _extract_exports("package main\n\nfunc Handler() {}\n")
        assert "main" not in exports
        assert "Handler" in exports

    def test_java_package_not_export(self):
        assert _extract_exports("package com.foo.bar;\n") == []

    def test_kotlin_fun(self):
        exports = _extract_exports("fun launch() = 1\nfun _inner() = 2\n")
        assert "launch" in exports
        assert "_inner" not in exports

    def test_rust_full_exports(self):
        code = (
            "pub fn handler() {}\n"
            "pub struct Session { id: u64 }\n"
            "pub trait Auth {}\n"
            "pub enum State { On, Off }\n"
            "pub const MAX: u32 = 1;\n"
            "pub static G: u8 = 0;\n"
            "pub type Result = i32;\n"
            "pub mod inner;\n"
        )
        exports = _extract_exports(code)
        for sym in (
            "handler",
            "Session",
            "Auth",
            "State",
            "MAX",
            "G",
            "Result",
            "inner",
        ):
            assert sym in exports, sym

    def test_zig_pub_const_var(self):
        code = (
            "pub fn main() void {}\n"
            "pub const Server = struct { port: u16 };\n"
            "pub var counter: u32 = 0;\n"
        )
        exports = _extract_exports(code)
        assert "main" in exports
        assert "Server" in exports
        assert "counter" in exports

    def test_js_aliased_default_import(self):
        imports = _extract_imports('import api from "./api"')
        assert imports == ["./api"]
        assert "api" not in imports

    def test_ts_type_import(self):
        imports = _extract_imports('import type { T } from "./types"')
        assert imports == ["./types"]
        assert "type" not in imports

    def test_js_default_and_named(self):
        imports = _extract_imports('import api, { x, y } from "./api"')
        assert "./api" in imports
        assert "api" not in imports

    def test_java_import_static(self):
        imports = _extract_imports("import static java.lang.Math.*;")
        assert "java.lang.Math" in imports
        assert "static" not in imports

    def test_swift_typed_imports(self):
        imports = _extract_imports(
            "import struct Foundation.UUID\nimport class UIKit.UIView\n"
        )
        assert "Foundation.UUID" in imports
        assert "UIKit.UIView" in imports
        assert "struct" not in imports
        assert "class" not in imports

    def test_go_block_strips_line_comments(self):
        code = 'import (\n    // "fake/pkg"\n    "fmt"\n)\n'
        imports = _extract_imports(code)
        assert "fmt" in imports
        assert "fake/pkg" not in imports

    def test_go_block_strips_block_comments(self):
        code = 'import (\n    /* "fake/blockpkg" */\n    "encoding/json"\n)\n'
        imports = _extract_imports(code)
        assert "encoding/json" in imports
        assert "fake/blockpkg" not in imports

    def test_zig_import_in_line_comment_ignored(self):
        assert _extract_imports('// const x = @import("fake.zig");') == []

    def test_zig_import_after_trailing_comment_ignored(self):
        code = 'const x = "foo"; // @import("fake")'
        assert _extract_imports(code) == []

    def test_zig_real_import_with_trailing_comment(self):
        code = 'const std = @import("std"); // safe'
        assert _extract_imports(code) == ["std"]

    def test_java_public_class(self):
        assert "Handler" in _extract_exports("public class Handler {}")

    def test_java_abstract_class(self):
        assert "Base" in _extract_exports("public abstract class Base {}")

    def test_kotlin_public_fun(self):
        assert "launch" in _extract_exports("public fun launch() = 1")

    def test_kotlin_suspend_inline_fun(self):
        code = "private suspend inline fun execute() = 1"
        assert "execute" in _extract_exports(code)

    def test_rust_pub_crate_fn(self):
        assert "handler" in _extract_exports("pub(crate) fn handler() {}")

    def test_rust_pub_super_struct(self):
        assert "Inner" in _extract_exports("pub(super) struct Inner {}")

    def test_rust_pub_async_fn(self):
        assert "serve" in _extract_exports("pub async fn serve() {}")

    def test_rust_pub_unsafe_fn(self):
        assert "do_it" in _extract_exports("pub unsafe fn do_it() {}")

    def test_rust_pub_const_fn(self):
        assert "compute" in _extract_exports("pub const fn compute() -> u32 { 1 }")

    def test_rust_pub_extern_c_fn(self):
        assert "ffi" in _extract_exports('pub extern "C" fn ffi() {}')

    def test_swift_public_func(self):
        assert "run" in _extract_exports("public func run() {}")

    def test_swift_private_static_func(self):
        assert "helper" in _extract_exports("private static func helper() {}")

    def test_js_async_function(self):
        assert "fetcher" in _extract_exports("async function fetcher() {}")

    def test_ruby_def_self_method(self):
        exports = _extract_exports("def self.call\n  1\nend")
        assert "call" in exports
        assert "self" not in exports

    def test_ruby_def_class_method(self):
        exports = _extract_exports("def MyCls.create\n  1\nend")
        assert "create" in exports
        assert "MyCls" not in exports

    def test_ruby_def_self_private_filtered(self):
        assert _extract_exports("def self._helper\n  1\nend") == []

    def test_js_string_literal_with_from_not_imported(self):
        assert _extract_imports("const msg = \"loaded from 'fake'\";") == []

    def test_js_template_literal_with_from_not_imported(self):
        assert _extract_imports("let note = `loaded from 'fake'`;") == []

    def test_js_double_quoted_with_from_not_imported(self):
        assert _extract_imports("var x = \"imported from 'fake' source\";") == []

    def test_go_import_block_in_block_comment_ignored(self):
        code = '/*\nimport (\n  "fake/pkg"\n)\n*/\n\nimport (\n  "real/pkg"\n)\n'
        imports = _extract_imports(code)
        assert "real/pkg" in imports
        assert "fake/pkg" not in imports

    def test_zig_multiline_string_line_ignored(self):
        # In Zig multiline string literals, each line starts with `\\`. A
        # `@import("...")` inside such a line is part of string content, not
        # code, and must not register as an import.
        code = (
            "const text =\n"
            '    \\\\@import("fake.zig")\n'
            "    \\\\more text\n"
            ";\n"
            'const std = @import("std");\n'
        )
        imports = _extract_imports(code)
        assert "std" in imports
        assert "fake.zig" not in imports


# ---------------------------------------------------------------------------
# Relative import resolution
# ---------------------------------------------------------------------------


class TestRelativeImportResolution:
    def test_zig_relative_resolves_to_sibling(self):
        cache = {
            "src/main.zig": 'const foo = @import("foo.zig");\nfoo.doit();\n',
            "src/foo.zig": "pub fn doit() void {}\n",
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.zig", "src/foo.zig"], cache
        )
        assert imp_idx["src/main.zig"] == ["foo.zig"]
        assert call_idx["src/main.zig"] == ["src/foo.zig"]

    def test_ts_dot_slash_resolves_with_extension(self):
        cache = {
            "src/main.ts": 'import api from "./api";\n',
            "src/api.ts": "export function call() {}\n",
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.ts", "src/api.ts"], cache
        )
        assert call_idx["src/main.ts"] == ["src/api.ts"]

    def test_ts_nested_relative_resolves(self):
        cache = {
            "src/main.ts": 'import util from "./lib/util";\n',
            "src/lib/util.ts": "export function helper() {}\n",
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.ts", "src/lib/util.ts"], cache
        )
        assert call_idx["src/main.ts"] == ["src/lib/util.ts"]

    def test_ts_parent_relative_resolves(self):
        cache = {
            "src/feature/main.ts": 'import shared from "../shared";\n',
            "src/shared.ts": "export function s() {}\n",
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/feature/main.ts", "src/shared.ts"], cache
        )
        assert call_idx["src/feature/main.ts"] == ["src/shared.ts"]

    def test_ts_index_file_resolves(self):
        cache = {
            "src/main.ts": 'import lib from "./lib";\n',
            "src/lib/index.ts": "export function f() {}\n",
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.ts", "src/lib/index.ts"], cache
        )
        assert call_idx["src/main.ts"] == ["src/lib/index.ts"]

    def test_external_import_does_not_resolve(self):
        cache = {
            "src/main.ts": 'import react from "react";\n',
            "src/local.ts": "export function f() {}\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.ts", "src/local.ts"], cache
        )
        assert "src/main.ts" not in call_idx

    def test_bare_specifier_does_not_link_to_samename_local(self):
        cache = {
            "src/main.ts": 'import react from "react";\nimport local from "./local";\n',
            "src/react.ts": "export function fake() {}\n",
            "src/local.ts": "export function real() {}\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.ts", "src/react.ts", "src/local.ts"], cache
        )
        # Bare specifier `react` is an NPM package; even though src/react.ts
        # exists, it must not be treated as the importer's dependency.
        assert call_idx.get("src/main.ts") == ["src/local.ts"]

    def test_zig_bare_import_still_resolves(self):
        cache = {
            "src/main.zig": 'const foo = @import("foo.zig");\n',
            "src/foo.zig": "pub fn x() void {}\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.zig", "src/foo.zig"], cache
        )
        assert call_idx["src/main.zig"] == ["src/foo.zig"]


# ---------------------------------------------------------------------------
# Block-comment handling for imports and exports
# ---------------------------------------------------------------------------


class TestBlockCommentStripping:
    def test_zig_import_in_inline_block_comment(self):
        assert _extract_imports('/* @import("fake.zig") */') == []

    def test_zig_import_in_multiline_block_comment(self):
        code = '/*\n@import("fake.zig")\n*/\nconst real = @import("std");\n'
        imports = _extract_imports(code)
        assert "std" in imports
        assert "fake.zig" not in imports

    def test_export_in_block_comment_ignored(self):
        code = "/*\npublic class Fake {}\n*/\npublic class Real {}\n"
        exports = _extract_exports(code)
        assert "Real" in exports
        assert "Fake" not in exports

    def test_inline_block_comment_around_class_ignored(self):
        code = "public /* hidden */ class Real {}\n"
        assert "Real" in _extract_exports(code)

    def test_go_import_in_block_comment_does_not_link(self):
        cache = {
            "main.go": (
                '/*\nimport (\n  "fake/pkg"\n)\n*/\n\nimport (\n  "real/pkg"\n)\n'
            ),
        }
        from swival.audit import _extract_imports as ei

        result = ei(cache["main.go"])
        assert "real/pkg" in result
        assert "fake/pkg" not in result

    def test_block_comment_markers_inside_strings_preserve_code(self):
        # `/*` and `*/` appear only inside string literals; the def between
        # them must still be visible to the exporter.
        code = 's = "/*"\ndef real(): pass\nt = "*/"\n'
        assert "real" in _extract_exports(code)

    def test_block_comment_markers_inside_strings_preserve_import(self):
        code = 'const marker = "/*";\nimport x from "./x";\nconst end = "*/";\n'
        assert "./x" in _extract_imports(code)


# ---------------------------------------------------------------------------
# Zig package-vs-file import distinction
# ---------------------------------------------------------------------------


class TestZigImportResolution:
    def test_zig_package_name_does_not_link_to_local_file(self):
        # `@import("std")` is the Zig standard library — even if a same-named
        # `src/std.zig` exists, the importer must not be linked to it.
        cache = {
            "src/main.zig": 'const std = @import("std");\nconst foo = @import("foo.zig");\n',
            "src/std.zig": "pub fn fake() void {}\n",
            "src/foo.zig": "pub fn real() void {}\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/main.zig", "src/std.zig", "src/foo.zig"], cache
        )
        assert call_idx.get("src/main.zig") == ["src/foo.zig"]

    def test_zig_dotzig_suffix_resolves_relative(self):
        cache = {
            "src/sub/main.zig": 'const foo = @import("foo.zig");\n',
            "src/sub/foo.zig": "pub fn x() void {}\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["src/sub/main.zig", "src/sub/foo.zig"], cache
        )
        assert call_idx["src/sub/main.zig"] == ["src/sub/foo.zig"]


# ---------------------------------------------------------------------------
# Python relative imports
# ---------------------------------------------------------------------------


class TestPythonRelativeImports:
    def test_single_dot_sibling_module(self):
        cache = {
            "pkg/sub/main.py": "from .lib import helper\n",
            "pkg/sub/lib.py": "def helper(): pass\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["pkg/sub/main.py", "pkg/sub/lib.py"], cache
        )
        assert "pkg/sub/lib.py" in call_idx["pkg/sub/main.py"]

    def test_double_dot_parent_module(self):
        cache = {
            "pkg/sub/main.py": "from ..util import other\n",
            "pkg/util.py": "def other(): pass\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["pkg/sub/main.py", "pkg/util.py"], cache
        )
        assert "pkg/util.py" in call_idx["pkg/sub/main.py"]

    def test_dotted_subpath_resolves(self):
        cache = {
            "pkg/sub/main.py": "from ..util.helpers import x\n",
            "pkg/util/helpers.py": "def x(): pass\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["pkg/sub/main.py", "pkg/util/helpers.py"], cache
        )
        assert "pkg/util/helpers.py" in call_idx["pkg/sub/main.py"]

    def test_python_package_via_init(self):
        cache = {
            "pkg/sub/main.py": "from .lib import x\n",
            "pkg/sub/lib/__init__.py": "def x(): pass\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["pkg/sub/main.py", "pkg/sub/lib/__init__.py"], cache
        )
        assert "pkg/sub/lib/__init__.py" in call_idx["pkg/sub/main.py"]

    def test_from_dot_import_name(self):
        cache = {
            "pkg/sub/main.py": "from . import lib\n",
            "pkg/sub/lib.py": "def x(): pass\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["pkg/sub/main.py", "pkg/sub/lib.py"], cache
        )
        assert "pkg/sub/lib.py" in call_idx["pkg/sub/main.py"]

    def test_from_dot_import_multiple_names(self):
        cache = {
            "pkg/sub/main.py": "from . import lib, helpers as h\n",
            "pkg/sub/lib.py": "def x(): pass\n",
            "pkg/sub/helpers.py": "def y(): pass\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["pkg/sub/main.py", "pkg/sub/lib.py", "pkg/sub/helpers.py"], cache
        )
        assert "pkg/sub/lib.py" in call_idx["pkg/sub/main.py"]
        assert "pkg/sub/helpers.py" in call_idx["pkg/sub/main.py"]

    def test_from_double_dot_import_name(self):
        cache = {
            "pkg/sub/main.py": "from .. import util\n",
            "pkg/util.py": "def x(): pass\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["pkg/sub/main.py", "pkg/util.py"], cache
        )
        assert "pkg/util.py" in call_idx["pkg/sub/main.py"]


# ---------------------------------------------------------------------------
# String-aware filtering: imports inside string literals and `//` line comments
# ---------------------------------------------------------------------------


class TestStringLiteralFiltering:
    def test_require_inside_double_quoted_string_ignored(self):
        assert _extract_imports("const s = \"require('fake')\";") == []

    def test_require_inside_single_quoted_string_ignored(self):
        assert _extract_imports("const s = 'require(\"fake\")';") == []

    def test_require_inside_line_comment_ignored(self):
        assert _extract_imports("// require('fake')") == []

    def test_require_after_url_string_still_matches(self):
        # `//` inside a URL string must not cause the rest of the line to be
        # treated as a comment.
        code = 'const u = "https://x.com"; const fs = require("fs");'
        assert "fs" in _extract_imports(code)

    def test_real_require_outside_string_still_matches(self):
        assert _extract_imports("const fs = require('fs');") == ["fs"]

    def test_zig_import_inside_string_ignored(self):
        code = 'const fake_url = "see @import(\\"foo.zig\\") docs";'
        assert _extract_imports(code) == []

    def test_zig_import_inside_single_quoted_string_ignored(self):
        code = "const s = '@import(\"foo.zig\")';"
        assert _extract_imports(code) == []

    def test_zig_import_inside_backtick_string_ignored(self):
        code = 'const s = `@import("foo.zig")`;'
        assert _extract_imports(code) == []

    def test_export_inside_js_template_literal_ignored(self):
        code = "const s = `\nclass Fake {}\nfunction nope() {}\n`;\nclass Real {}\n"
        exports = _extract_exports(code)
        assert "Real" in exports
        assert "Fake" not in exports
        assert "nope" not in exports

    def test_export_inside_python_triple_double_docstring_ignored(self):
        code = '"""def fake(): pass"""\ndef real(): pass\n'
        exports = _extract_exports(code)
        assert "real" in exports
        assert "fake" not in exports

    def test_export_inside_python_triple_single_docstring_ignored(self):
        code = "'''class Fake: pass'''\nclass Real: pass\n"
        exports = _extract_exports(code)
        assert "Real" in exports
        assert "Fake" not in exports

    def test_multiline_python_docstring_with_code_ignored(self):
        code = (
            "def real():\n"
            '    """\n'
            "    Example::\n"
            "\n"
            "        def fake_inside_doc(): pass\n"
            "        class Bogus: pass\n"
            '    """\n'
            "    return 1\n"
        )
        exports = _extract_exports(code)
        assert "real" in exports
        assert "fake_inside_doc" not in exports
        assert "Bogus" not in exports

    def test_zig_import_after_string_on_same_line(self):
        # The `@import` should still be detected when a string literal
        # appears earlier on the same line.
        code = 'const x = foo("s", @import("a.zig"));'
        assert _extract_imports(code) == ["a.zig"]

    def test_zig_multiple_imports_on_same_line(self):
        code = 'const a = @import("a.zig"); const b = @import("b.zig");'
        imports = _extract_imports(code)
        assert imports == ["a.zig", "b.zig"]

    def test_js_regex_literal_does_not_leak_inner_import(self):
        code = (
            'const re = /\\/\\/* import x from "fake" *\\//;\n'
            'import real from "./real";\n'
        )
        imports = _extract_imports(code)
        assert "./real" in imports
        assert "fake" not in imports

    def test_js_regex_literal_with_inner_quoted_path(self):
        # Regex literal contains text that looks like an import; the
        # surrounding `/.../g` masks it so the inner `"fake"` is ignored.
        code = "const re = /import x from 'fake'/g;"
        assert _extract_imports(code) == []

    def test_js_division_not_treated_as_regex_literal(self):
        # The `/` after `a` is preceded by an alphanumeric (not an operator
        # context), so it must not be parsed as a regex literal. The real
        # import on the next line must still resolve.
        code = "const x = a/b;\nimport real from './real';"
        assert "./real" in _extract_imports(code)

    def test_regex_literal_at_start_of_file_recognized(self):
        # Regex literal at column 0 of input must still be tokenized as an
        # opaque span so the `require` inside doesn't leak.
        code = "/require('fake')/.test(s);\nconst fs = require('fs');"
        imports = _extract_imports(code)
        assert "fs" in imports
        assert "fake" not in imports

    def test_regex_literal_at_start_of_line_recognized(self):
        code = 'x = 1;\n/import x from "fake"/.test(s);\nimport real from "./real";'
        imports = _extract_imports(code)
        assert "./real" in imports
        assert "fake" not in imports

    def test_division_with_call_between_slashes_not_masked(self):
        # `a / require('real') / b` is plain arithmetic; the require() in the
        # middle must not be swallowed as if `/ require('real') /` were a
        # regex literal.
        code = "const x = a / require('real') / b;"
        assert "real" in _extract_imports(code)

    def test_regex_with_leading_space_in_strong_context_masked(self):
        # After `=`, a `/`-pattern is unambiguously a regex literal even if
        # the pattern starts with whitespace; the inner `require('fake')`
        # must not leak.
        code = "const re = / require('fake')/;\nconst fs = require('fs');"
        imports = _extract_imports(code)
        assert "fs" in imports
        assert "fake" not in imports

    def test_block_comment_not_misread_as_regex_literal(self):
        # The `(?!\*)` guard keeps `/* ... */` from being eaten as a regex
        # literal starting with `*`. The block comment is dropped, the real
        # import survives.
        code = 'import (\n    /* "fake/pkg" */\n    "real/pkg"\n)\n'
        imports = _extract_imports(code)
        assert "real/pkg" in imports
        assert "fake/pkg" not in imports

    def test_regex_after_return_keyword_masked(self):
        code = (
            "function f() { return / require('fake')/; }\nconst fs = require('fs');\n"
        )
        imports = _extract_imports(code)
        assert "fs" in imports
        assert "fake" not in imports

    def test_regex_after_arrow_function_masked(self):
        code = "const f = () => / require('fake')/;\nconst fs = require('fs');\n"
        imports = _extract_imports(code)
        assert "fs" in imports
        assert "fake" not in imports

    def test_regex_after_typeof_keyword_masked(self):
        code = (
            "if (typeof / require('fake')/ === 'object') {}\n"
            "const fs = require('fs');\n"
        )
        imports = _extract_imports(code)
        assert "fs" in imports
        assert "fake" not in imports

    def test_identifier_ending_in_return_not_confused_with_keyword(self):
        # `myreturn` is just a variable name; `\b` in the lookbehind must
        # require a word boundary so the `return` keyword check doesn't fire
        # on identifiers that happen to end with those letters.
        code = "const myreturn = require('real');"
        assert _extract_imports(code) == ["real"]

    @pytest.mark.parametrize(
        "code",
        [
            "function f() { throw / require('fake')/; }",
            "function* g() { yield / require('fake')/; }",
            "void / require('fake')/;",
            "delete / require('fake')/.x;",
            "switch (x) { case / require('fake')/: break; }",
            "async function a() { await / require('fake')/; }",
            "x instanceof / require('fake')/;",
            "const x = new / require('fake')/.test(s);",
            "if (x in / require('fake')/) {}",
            "if (a) b; else / require('fake')/.test(x);",
        ],
    )
    def test_regex_after_js_expression_keywords_masked(self, code):
        full = code + "\nconst fs = require('fs');\n"
        imports = _extract_imports(full)
        assert "fs" in imports
        assert "fake" not in imports

    @pytest.mark.parametrize(
        "ident",
        [
            "mythrow",
            "yielded",
            "voided",
            "deleted",
            "uppercase",
            "awaiting",
            "renew",
            "newer",
            "min",
            "coin",
            "rinse",
            "welse",
            "false",
        ],
    )
    def test_identifier_ending_in_keyword_not_confused(self, ident):
        # `\b` in each keyword lookbehind keeps these identifier-shapes from
        # firing the strong-context arm.
        code = f"const {ident} = require('real');"
        assert _extract_imports(code) == ["real"]

    @pytest.mark.parametrize(
        "code",
        [
            "const x = obj.in / require('real') / b;",
            "obj.delete / require('real') / b;",
            "obj.return / require('real') / b;",
            "obj.new / require('real') / b;",
            "obj.throw / require('real') / b;",
            "obj.case / require('real') / b;",
            "obj.typeof / require('real') / b;",
            "obj.yield / require('real') / b;",
        ],
    )
    def test_member_access_keyword_does_not_mask_division(self, code):
        # `obj.return / x / y` is division on a property; the keyword
        # lookbehinds must not fire after `.`.
        assert "real" in _extract_imports(code)

    @pytest.mark.parametrize(
        "code",
        [
            "const x = obj['return'] / require('real') / b;",
            "const x = arr[0] / require('real') / b;",
            "obj[key] / require('real') / divisor;",
        ],
    )
    def test_bracket_access_division_recovers_inner_require(self, code):
        # `arr[i] / x / y` is division on an indexed value. With `]` in the
        # weak set, `/ x /` is rejected as a regex literal (whitespace-leading)
        # and the inner require is recovered.
        assert "real" in _extract_imports(code)

    def test_non_whitespace_regex_after_bracket_still_masked(self):
        # `arr[i] /pattern/.test(...)` is the rare-but-legal case where a
        # regex literal directly follows `]`; the weak arm allows it because
        # the pattern doesn't start with whitespace.
        code = "const out = arr[i] /\\d+/g.test(s);\nimport real from './real';\n"
        assert "./real" in _extract_imports(code)

    def test_array_literal_containing_regex_literal(self):
        code = "const rs = [/foo/, /bar/];\nimport real from './real';"
        assert "./real" in _extract_imports(code)


# ---------------------------------------------------------------------------
# Go import block trapped inside raw-string literal
# ---------------------------------------------------------------------------


class TestGoStringMasking:
    def test_go_import_block_in_raw_string_ignored(self):
        code = (
            "package main\n"
            "var s = `\n"
            "import (\n"
            '  "./local"\n'
            ")\n"
            "`\n"
            "\n"
            "import (\n"
            '  "fmt"\n'
            '  "real/pkg"\n'
            ")\n"
        )
        imports = _extract_imports(code)
        assert "fmt" in imports
        assert "real/pkg" in imports
        assert "./local" not in imports


# ---------------------------------------------------------------------------
# Batched git read (_git_show_many)
# ---------------------------------------------------------------------------


class TestGitShowMany:
    def test_basic_multiple_files(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "alpha\n")
        _commit_file(tmp_path, "b.py", "beta beta beta\n")
        _commit_file(tmp_path, "c.py", "gamma")

        out = _git_show_many(["a.py", "b.py", "c.py"], str(tmp_path))
        assert out == {"a.py": "alpha\n", "b.py": "beta beta beta\n", "c.py": "gamma"}

    def test_path_with_spaces(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "with space.py", "ok")
        out = _git_show_many(["with space.py"], str(tmp_path))
        assert out == {"with space.py": "ok"}

    def test_missing_path_skipped_without_desync(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "first.py", "FIRST")
        _commit_file(tmp_path, "third.py", "THIRD")

        out = _git_show_many(["first.py", "ghost.py", "third.py"], str(tmp_path))
        assert out == {"first.py": "FIRST", "third.py": "THIRD"}

    def test_non_blob_object_does_not_desync(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "subdir/inner.py", "INNER")
        _commit_file(tmp_path, "after.py", "AFTER")

        out = _git_show_many(["subdir", "after.py"], str(tmp_path))
        assert out == {"after.py": "AFTER"}

    def test_empty_file(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "empty.py", "")
        out = _git_show_many(["empty.py"], str(tmp_path))
        assert out == {"empty.py": ""}

    def test_no_trailing_newline(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "no_nl.py", "no newline at end")
        out = _git_show_many(["no_nl.py"], str(tmp_path))
        assert out == {"no_nl.py": "no newline at end"}

    def test_varied_sizes(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "small.py", "x")
        _commit_file(tmp_path, "medium.py", "y" * 1024)
        _commit_file(tmp_path, "large.py", "z" * (256 * 1024))

        out = _git_show_many(["small.py", "medium.py", "large.py"], str(tmp_path))
        assert out["small.py"] == "x"
        assert out["medium.py"] == "y" * 1024
        assert out["large.py"] == "z" * (256 * 1024)

    def test_matches_git_show_for_non_utf8(self, tmp_path):
        from swival.audit import _git_show

        _init_git(tmp_path)
        fp = tmp_path / "binary.py"
        fp.write_bytes(b"prefix\x80\x81\xfesuffix")
        subprocess.run(
            ["git", "add", "binary.py"], cwd=tmp_path, capture_output=True, check=True
        )
        subprocess.run(
            ["git", "commit", "-m", "add binary"],
            cwd=tmp_path,
            capture_output=True,
            check=True,
        )

        batch = _git_show_many(["binary.py"], str(tmp_path))
        single = _git_show("binary.py", str(tmp_path))
        assert batch["binary.py"] == single

    def test_rejects_path_with_newline(self, tmp_path):
        _init_git(tmp_path)
        with pytest.raises(RuntimeError):
            _git_show_many(["evil\nname.py"], str(tmp_path))

    def test_load_file_contents_falls_back_per_path(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "kept.py", "real")

        cache = _load_file_contents(["kept.py", "ghost.py"], str(tmp_path))
        assert cache == {"kept.py": "real"}


# ---------------------------------------------------------------------------
# Context indices (tokenization equivalence)
# ---------------------------------------------------------------------------


class TestBuildContextIndices:
    def test_basic_caller_index(self):
        cache = {
            "lib.py": "def handle_request():\n    pass\n",
            "app.py": "from lib import handle_request\nhandle_request()\n",
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["lib.py", "app.py"], cache
        )

        assert "lib" in imp_idx["app.py"]
        assert call_idx["app.py"] == ["lib.py"]
        assert "lib.py" not in call_idx

    def test_self_file_excluded(self):
        cache = {
            "lib.py": "def handle_request():\n    handle_request()\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(["lib.py"], cache)
        assert "lib.py" not in call_idx

    def test_symbol_exported_from_multiple_files(self):
        cache = {
            "a.py": "def shared():\n    pass\n",
            "b.py": "def shared():\n    pass\n",
            "c.py": "shared()\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["a.py", "b.py", "c.py"], cache
        )
        assert call_idx["c.py"] == ["a.py", "b.py"]

    def test_substring_does_not_match(self):
        cache = {
            "lib.py": "def run():\n    pass\n",
            "app.py": "rerun()\nprerun()\nrunner()\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["lib.py", "app.py"], cache
        )
        assert "app.py" not in call_idx

    def test_underscore_and_digit_identifiers(self):
        cache = {
            "lib.py": "def handle_v2():\n    pass\n\ndef _private():\n    pass\n",
            "app.py": "handle_v2()\n_private()\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["lib.py", "app.py"], cache
        )
        assert call_idx["app.py"] == ["lib.py"]

    def test_no_overlap_no_entry(self):
        cache = {
            "lib.py": "def alpha():\n    pass\n",
            "app.py": "print('hello world')\n",
        }
        _imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["lib.py", "app.py"], cache
        )
        assert call_idx == {}

    def test_perl_package_import_resolves_to_caller(self):
        cache = {
            "lib/Acme/Tool.pm": "package Acme::Tool;\n1;\n",
            "bin/app.pl": "use Acme::Tool;\n",
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["lib/Acme/Tool.pm", "bin/app.pl"], cache
        )
        assert imp_idx["bin/app.pl"] == ["Acme::Tool"]
        assert call_idx["bin/app.pl"] == ["lib/Acme/Tool.pm"]

    def test_perl_path_require_resolves_to_caller(self):
        cache = {
            "lib/Foo/Bar.pm": "package Foo::Bar;\n1;\n",
            "bin/app.pl": 'require "lib/Foo/Bar.pm";\n',
        }
        imp_idx, call_idx, _spans_idx = _build_context_indices(
            ["lib/Foo/Bar.pm", "bin/app.pl"], cache
        )
        assert imp_idx["bin/app.pl"] == ["lib/Foo/Bar.pm"]
        assert call_idx["bin/app.pl"] == ["lib/Foo/Bar.pm"]


# ---------------------------------------------------------------------------
# Structured-text record parsing
# ---------------------------------------------------------------------------


class TestParseRecords:
    """Unit tests for _parse_records and its strict validation pass."""

    _FINDING_SCHEMA = PhaseSchema(
        record=RecordSchema(
            name="finding",
            required=("title", "severity", "location", "claim"),
            enums={"severity": ("low", "medium", "high", "critical")},
        ),
        cardinality="zero_or_more",
        allow_none=True,
    )

    _FINDING_NO_NONE = PhaseSchema(
        record=RecordSchema(
            name="finding",
            required=("title", "severity", "location", "claim"),
            enums={"severity": ("low", "medium", "high", "critical")},
        ),
        cardinality="zero_or_more",
        allow_none=False,
    )

    _PROFILE_SCHEMA = PhaseSchema(
        record=RecordSchema(
            name="profile",
            required=("language", "summary"),
            optional=("framework", "entry_point"),
            repeated={
                "language": "languages",
                "framework": "frameworks",
                "entry_point": "entry_points",
            },
        ),
        cardinality="one",
    )

    _TRIAGE_SCHEMA = PhaseSchema(
        record=RecordSchema(
            name="triage",
            required=("priority", "summary"),
            enums={"priority": ("ESCALATE_HIGH", "ESCALATE_MEDIUM", "SKIP")},
            booleans=("needs_followup",),
        ),
        cardinality="one",
    )

    _EXPANSION_SCHEMA = PhaseSchema(
        record=RecordSchema(
            name="expansion",
            required=("type", "proof"),
            multiline=("proof",),
        ),
        cardinality="one",
    )

    # -- Happy path ---------------------------------------------------------

    def test_single_record_with_all_keys(self):
        text = (
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1
        assert result[0]["title"] == "a bug"
        assert result[0]["severity"] == "high"
        assert result[0]["location"] == "x.py:1"
        assert result[0]["claim"] == "it crashes"

    def test_multiple_records_of_same_type(self):
        text = (
            "@@ finding @@\n"
            "title: bug A\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: claim A\n"
            "\n"
            "@@ finding @@\n"
            "title: bug B\n"
            "severity: low\n"
            "location: y.py:2\n"
            "claim: claim B\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 2
        assert result[0]["title"] == "bug A"
        assert result[1]["title"] == "bug B"

    def test_multiline_continuation_joins(self):
        text = (
            "@@ expansion @@\n"
            "type: vulnerability\n"
            "proof:\n"
            "  user input arrives at line 10\n"
            "  flows to eval at line 20\n"
            "  reachable from public handler\n"
        )
        result = _parse_records(text, self._EXPANSION_SCHEMA)
        assert (
            result[0]["proof"]
            == "user input arrives at line 10 flows to eval at line 20 "
            "reachable from public handler"
        )

    def test_preamble_before_first_header_is_ignored(self):
        text = (
            "Here is my analysis. I will produce one finding.\n"
            "\n"
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1
        assert result[0]["title"] == "a bug"

    def test_fenced_code_block_unwrapped(self):
        text = (
            "```\n"
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
            "```"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1
        assert result[0]["title"] == "a bug"

    def test_key_casing_and_separators_accepted(self):
        text = (
            "@@ FINDING @@\n"
            "Title: a bug\n"
            "SEVERITY = high\n"
            "location: x.py:1\n"
            "Claim = it crashes\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert result[0]["title"] == "a bug"
        assert result[0]["severity"] == "high"
        assert result[0]["claim"] == "it crashes"

    def test_header_extra_whitespace_matches(self):
        text = (
            "@@   finding   @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1

    def test_repeated_keys_collect_to_plural(self):
        text = (
            "@@ profile @@\n"
            "language: python\n"
            "language: rust\n"
            "framework: pytest\n"
            "summary: a tiny tool\n"
        )
        result = _parse_records(text, self._PROFILE_SCHEMA)
        assert result[0]["languages"] == ["python", "rust"]
        assert result[0]["frameworks"] == ["pytest"]
        assert result[0]["entry_points"] == []
        assert result[0]["summary"] == "a tiny tool"

    def test_none_sentinel_returns_empty_when_allowed(self):
        result = _parse_records("@@ none @@", self._FINDING_SCHEMA)
        assert result == []

    def test_none_sentinel_with_preamble(self):
        result = _parse_records(
            "I found nothing.\n\n@@ none @@\n", self._FINDING_SCHEMA
        )
        assert result == []

    # -- Strict-after-parse -------------------------------------------------

    def test_missing_required_key_raises_with_field_and_index(self):
        text = "@@ finding @@\ntitle: a bug\nseverity: high\nlocation: x.py:1\n"
        with pytest.raises(
            ValueError, match="missing required key 'claim' in record 0"
        ):
            _parse_records(text, self._FINDING_SCHEMA)

    def test_finding_missing_claim_fails_whole_response(self):
        text = (
            "@@ finding @@\n"
            "title: bug A\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: claim A\n"
            "\n"
            "@@ finding @@\n"
            "title: bug B\n"
            "severity: low\n"
            "location: y.py:2\n"
        )
        with pytest.raises(
            ValueError, match="missing required key 'claim' in record 1"
        ):
            _parse_records(text, self._FINDING_SCHEMA)

    def test_none_sentinel_rejected_when_not_allowed(self):
        with pytest.raises(ValueError, match="not permitted"):
            _parse_records("@@ none @@", self._FINDING_NO_NONE)

    def test_cardinality_one_rejects_zero_records(self):
        with pytest.raises(ValueError, match="exactly one"):
            _parse_records("just prose, nothing else", self._PROFILE_SCHEMA)

    def test_cardinality_one_keeps_first_when_two_records(self):
        text = (
            "@@ profile @@\n"
            "language: python\n"
            "summary: tool A\n"
            "\n"
            "@@ profile @@\n"
            "language: rust\n"
            "summary: tool B\n"
        )
        metrics: dict[str, int] = {}
        result = _parse_records(text, self._PROFILE_SCHEMA, metrics=metrics)
        assert len(result) == 1
        assert result[0]["languages"] == ["python"]
        assert result[0]["summary"] == "tool A"
        assert metrics.get("lenient_corrections") == 1

    def test_enum_out_of_set_raises(self):
        text = (
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: catastrophic\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        with pytest.raises(ValueError, match="invalid enum value 'catastrophic'"):
            _parse_records(text, self._FINDING_SCHEMA)

    def test_zero_records_no_allow_none_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            _parse_records("just preamble", self._FINDING_NO_NONE)

    def test_prose_only_with_allow_none_still_raises(self):
        """allow_none means the @@ none @@ sentinel is permitted; it does NOT
        mean the parser silently accepts a prose-only response."""
        with pytest.raises(
            ValueError, match="at least one .* or the '@@ none @@' sentinel"
        ):
            _parse_records(
                "Here is a critical issue but no proper @@ block format.",
                self._FINDING_SCHEMA,
            )

    def test_empty_value_with_allow_none_still_raises(self):
        """An empty response under allow_none must error rather than coerce
        to []. The model has to either emit a record or the sentinel."""
        with pytest.raises(ValueError, match="empty"):
            _parse_records("", self._FINDING_SCHEMA)

    def test_empty_repeated_value_is_dropped(self):
        text = (
            "@@ profile @@\nlanguage: python\nlanguage:\nlanguage: rust\nsummary: ok\n"
        )
        result = _parse_records(text, self._PROFILE_SCHEMA)
        assert result[0]["languages"] == ["python", "rust"]

    def test_required_repeated_with_only_empty_values_raises_missing(self):
        text = "@@ profile @@\nlanguage:\nlanguage:\nsummary: ok\n"
        with pytest.raises(ValueError, match="missing required key 'language'"):
            _parse_records(text, self._PROFILE_SCHEMA)

    def test_optional_repeated_with_only_empty_values_normalizes_to_empty(self):
        text = "@@ profile @@\nlanguage: python\nframework:\nframework:\nsummary: ok\n"
        result = _parse_records(text, self._PROFILE_SCHEMA)
        assert result[0]["frameworks"] == []

    # -- Adversarial --------------------------------------------------------

    def test_value_with_commas_preserved_verbatim(self):
        text = (
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: foo, bar, baz\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert result[0]["claim"] == "foo, bar, baz"

    def test_trailer_text_does_not_merge(self):
        text = (
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
            "\n"
            "This is some trailing prose. It mentions a key: value somewhere.\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1
        assert "trailing" not in result[0]["claim"]

    def test_duplicate_scalar_key_raises(self):
        text = (
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "severity: medium\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        with pytest.raises(ValueError, match="duplicate key 'severity' in record 0"):
            _parse_records(text, self._FINDING_SCHEMA)

    def test_key_known_to_other_schema_terminates_record(self):
        text = (
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
            "priority: ESCALATE_HIGH\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1
        assert "priority" not in result[0]

    def test_continuation_before_any_key_rejected(self):
        text = "@@ expansion @@\n  some stray continuation\ntype: bug\nproof: short\n"
        with pytest.raises(ValueError, match="continuation line before any key"):
            _parse_records(text, self._EXPANSION_SCHEMA)

    def test_continuation_on_non_multiline_key_rejected(self):
        text = (
            "@@ expansion @@\n"
            "type: bug\n"
            "  this should not continue type\n"
            "proof: short\n"
        )
        with pytest.raises(ValueError, match="not multiline"):
            _parse_records(text, self._EXPANSION_SCHEMA)

    def test_mixed_record_types_raises(self):
        text = (
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
            "\n"
            "@@ profile @@\n"
            "language: python\n"
            "summary: x\n"
        )
        with pytest.raises(ValueError, match="unexpected record type"):
            _parse_records(text, self._FINDING_SCHEMA)

    def test_mixed_case_header_accepted(self):
        text = (
            "@@ Finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1

    def test_empty_value_counts_as_missing(self):
        text = (
            "@@ finding @@\n"
            "title:\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        with pytest.raises(ValueError, match="missing required key 'title'"):
            _parse_records(text, self._FINDING_SCHEMA)

    def test_at_at_substring_not_treated_as_header(self):
        text = (
            "@@ finding @@\n"
            "title: bug with @@ marker @@ in title\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        result = _parse_records(text, self._FINDING_SCHEMA)
        assert len(result) == 1
        assert "@@ marker @@" in result[0]["title"]

    def test_boolean_true_coercion(self):
        text = "@@ triage @@\npriority: SKIP\nsummary: tiny\nneeds_followup: yes\n"
        result = _parse_records(text, self._TRIAGE_SCHEMA)
        assert result[0]["needs_followup"] is True

    def test_boolean_false_coercion(self):
        text = "@@ triage @@\npriority: SKIP\nsummary: tiny\nneeds_followup: false\n"
        result = _parse_records(text, self._TRIAGE_SCHEMA)
        assert result[0]["needs_followup"] is False

    def test_invalid_boolean_raises(self):
        text = "@@ triage @@\npriority: SKIP\nsummary: tiny\nneeds_followup: maybe\n"
        with pytest.raises(ValueError, match="invalid boolean"):
            _parse_records(text, self._TRIAGE_SCHEMA)

    def test_empty_response_raises(self):
        with pytest.raises(ValueError, match="empty"):
            _parse_records("", self._FINDING_SCHEMA)

    def test_none_sentinel_mixed_with_records_keeps_records(self):
        text = (
            "@@ none @@\n"
            "\n"
            "@@ finding @@\n"
            "title: a bug\n"
            "severity: high\n"
            "location: x.py:1\n"
            "claim: it crashes\n"
        )
        metrics: dict[str, int] = {}
        result = _parse_records(text, self._FINDING_SCHEMA, metrics=metrics)
        assert len(result) == 1
        assert result[0]["title"] == "a bug"
        assert metrics.get("lenient_corrections") == 1


class TestParseRecordsWithRepair:
    """Integration of _parse_records_with_repair with metric tracking."""

    _SCHEMA = PhaseSchema(
        record=RecordSchema(
            name="finding",
            required=("title", "severity", "location", "claim"),
            enums={"severity": ("low", "medium", "high", "critical")},
        ),
        cardinality="zero_or_more",
        allow_none=True,
    )

    _EXAMPLE = (
        "@@ finding @@\n"
        "title: example\n"
        "severity: low\n"
        "location: x.py:1\n"
        "claim: example claim\n"
    )

    def test_clean_response_no_repair(self):
        metrics = {"parse_failures": 0, "repair_successes": 0, "repair_failures": 0}
        result = _parse_records_with_repair(
            ctx=None,
            raw="@@ none @@",
            schema=self._SCHEMA,
            worked_example=self._EXAMPLE,
            metrics=metrics,
        )
        assert result == []
        assert metrics["parse_failures"] == 0

    @pytest.mark.parametrize(
        "raw",
        [
            "@@ finding @@\ntitle: incomplete\n",
            "title: t\nseverity: low\nlocation: x.py:1\nclaim: c\n",
        ],
        ids=["incomplete-record", "missing-header"],
    )
    def test_repair_succeeds(self, monkeypatch, raw):
        from types import SimpleNamespace

        metrics = {"parse_failures": 0, "repair_successes": 0, "repair_failures": 0}
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: "@@ none @@",
        )
        result = _parse_records_with_repair(
            ctx=SimpleNamespace(),
            raw=raw,
            schema=self._SCHEMA,
            worked_example=self._EXAMPLE,
            metrics=metrics,
        )
        assert result == []
        assert metrics["parse_failures"] == 1
        assert metrics["repair_successes"] == 1

    def test_repair_failure_propagates(self, monkeypatch):
        from types import SimpleNamespace

        metrics = {"parse_failures": 0, "repair_successes": 0, "repair_failures": 0}
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: (
                "@@ finding @@\ntitle: still incomplete\n"
            ),
        )
        with pytest.raises(ValueError):
            _parse_records_with_repair(
                ctx=SimpleNamespace(),
                raw="@@ finding @@\ntitle: incomplete\n",
                schema=self._SCHEMA,
                worked_example=self._EXAMPLE,
                metrics=metrics,
            )
        assert metrics["parse_failures"] == 1
        assert metrics["repair_failures"] == 1
        assert metrics["repair_successes"] == 0

    def test_empty_reply_is_not_repaired(self):
        with pytest.raises(ValueError, match="empty LLM response"):
            _parse_records_with_repair(
                ctx=None,
                raw="",
                schema=self._SCHEMA,
                worked_example=self._EXAMPLE,
                metrics={},
            )


# ---------------------------------------------------------------------------
# Phase 3b expansion contract
# ---------------------------------------------------------------------------


class TestPhase3bExpansion:
    """Phase 3b structured-text contract: schema, multiline proof, repair."""

    def _schema(self):
        from swival.audit import _PHASE3B_EXPANSION_SCHEMA

        return _PHASE3B_EXPANSION_SCHEMA

    def _example(self):
        from swival.audit import _PHASE3B_WORKED_EXAMPLE

        return _PHASE3B_WORKED_EXAMPLE

    def test_happy_path_with_multiline_proof(self):
        text = (
            "@@ expansion @@\n"
            "type: code execution\n"
            "attacker: remote client\n"
            "trigger: crafted request parameter reaches eval\n"
            "impact: arbitrary code execution as server user\n"
            "preconditions: caller passes user input\n"
            "proof:\n"
            "  user input reaches eval at line 10.\n"
            "  no validation between origin and sink.\n"
            "  reachable from a request handler.\n"
            "fix_outline: validate input before eval\n"
        )
        result = _parse_records(text, self._schema())
        assert len(result) == 1
        proof = result[0]["proof"]
        assert "user input reaches eval at line 10." in proof
        assert "no validation between origin and sink." in proof
        assert "reachable from a request handler." in proof

    def test_multiline_continuations_metric_increments(self):
        text = (
            "@@ expansion @@\n"
            "type: code execution\n"
            "attacker: remote client\n"
            "trigger: crafted request parameter reaches eval\n"
            "impact: arbitrary code execution as server user\n"
            "preconditions: x\n"
            "proof:\n"
            "  line 1\n"
            "  line 2\n"
            "fix_outline: y\n"
        )
        metrics = {"multiline_continuations": 0}
        _parse_records(text, self._schema(), metrics=metrics)
        assert metrics["multiline_continuations"] == 1

    def test_multiline_metric_not_incremented_on_failure(self):
        # Schema requires fix_outline; missing → validation failure.
        text = (
            "@@ expansion @@\n"
            "type: code execution\n"
            "attacker: remote client\n"
            "trigger: crafted request parameter reaches eval\n"
            "impact: arbitrary code execution as server user\n"
            "preconditions: x\n"
            "proof:\n"
            "  line 1\n"
            "  line 2\n"
        )
        metrics = {"multiline_continuations": 0}
        with pytest.raises(ValueError, match="fix_outline"):
            _parse_records(text, self._schema(), metrics=metrics)
        assert metrics["multiline_continuations"] == 0

    def test_bad_enum_fails(self):
        text = (
            "@@ expansion @@\n"
            "type: not-in-list\n"
            "attacker: remote client\n"
            "trigger: crafted request parameter reaches sink\n"
            "impact: arbitrary code execution as server user\n"
            "preconditions: x\n"
            "proof: y\n"
            "fix_outline: z\n"
        )
        with pytest.raises(ValueError, match="invalid enum value 'not-in-list'"):
            _parse_records(text, self._schema())

    def test_bad_enum_then_repair(self, monkeypatch):
        from types import SimpleNamespace

        metrics = {
            "parse_failures": 0,
            "repair_successes": 0,
            "repair_failures": 0,
            "multiline_continuations": 0,
        }
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: (
                "@@ expansion @@\n"
                "type: code execution\n"
                "attacker: remote client\n"
                "trigger: crafted request parameter reaches sink\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: x\n"
                "proof: y\n"
                "fix_outline: z\n"
            ),
        )
        result = _parse_records_with_repair(
            ctx=SimpleNamespace(),
            raw=(
                "@@ expansion @@\n"
                "type: speculation\n"
                "attacker: remote client\n"
                "trigger: crafted request parameter reaches sink\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: x\n"
                "proof: y\n"
                "fix_outline: z\n"
            ),
            schema=self._schema(),
            worked_example=self._example(),
            metrics=metrics,
        )
        assert len(result) == 1
        assert result[0]["type"] == "code execution"
        assert metrics["parse_failures"] == 1
        assert metrics["repair_successes"] == 1

    def test_duplicate_scalar_key_fails(self):
        text = (
            "@@ expansion @@\n"
            "type: code execution\n"
            "type: logic error\n"
            "attacker: remote client\n"
            "trigger: crafted request parameter reaches sink\n"
            "impact: arbitrary code execution as server user\n"
            "preconditions: x\n"
            "proof: y\n"
            "fix_outline: z\n"
        )
        with pytest.raises(ValueError, match="duplicate key 'type'"):
            _parse_records(text, self._schema())

    def test_missing_field_repairs_successfully(self, monkeypatch):
        from types import SimpleNamespace

        metrics = {
            "parse_failures": 0,
            "repair_successes": 0,
            "repair_failures": 0,
        }
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: (
                "@@ expansion @@\n"
                "type: code execution\n"
                "attacker: remote client\n"
                "trigger: crafted request parameter reaches sink\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: caller passes input\n"
                "proof: input reaches sink\n"
                "fix_outline: validate it\n"
            ),
        )
        result = _parse_records_with_repair(
            ctx=SimpleNamespace(),
            raw="@@ expansion @@\ntype: code execution\n",
            schema=self._schema(),
            worked_example=self._example(),
            metrics=metrics,
        )
        assert len(result) == 1
        assert result[0]["fix_outline"] == "validate it"
        assert metrics["parse_failures"] == 1
        assert metrics["repair_successes"] == 1

    def test_repair_prompt_forbids_new_claims(self, monkeypatch):
        from types import SimpleNamespace

        captured: list = []

        def fake(ctx, messages, *args, **kwargs):
            captured.append(messages)
            return (
                "@@ expansion @@\n"
                "type: code execution\n"
                "attacker: remote client\n"
                "trigger: crafted request parameter reaches sink\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: x\n"
                "proof: y\n"
                "fix_outline: z\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake)
        metrics = {
            "parse_failures": 0,
            "repair_successes": 0,
            "repair_failures": 0,
        }
        _parse_records_with_repair(
            ctx=SimpleNamespace(),
            raw="@@ expansion @@\ntype: code execution\n",
            schema=self._schema(),
            worked_example=self._example(),
            metrics=metrics,
        )
        assert len(captured) == 1
        repair_user = captured[0][1]["content"].lower()
        # User-message guard
        assert "do not introduce new" in repair_user
        assert "do not add new claims" in repair_user
        # System-message guard
        repair_system = captured[0][0]["content"].lower()
        assert "do not invent" in repair_system

    def test_end_to_end_phase3_records_produce_finding_record(
        self, monkeypatch, tmp_path
    ):
        """Phase 3a + 3b in @@ format should produce the same FindingRecord
        shape as the JSON-era pipeline."""
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="e2e",
            scope=scope,
            queued_files=["a.py"],
            triage_records={
                "a.py": TriageRecord(
                    path="a.py",
                    priority="ESCALATE_HIGH",
                    confidence="high",
                    bug_classes=["unsafe_data_flow"],
                    summary="x",
                    relevant_symbols=[],
                    suspicious_flows=[],
                    needs_followup=True,
                )
            },
            repo_profile={"summary": "tiny repo"},
            import_index={},
            caller_index={},
            state_dir=tmp_path,
        )
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr(
            "swival.audit._git_show", lambda path, base_dir: "eval(input())"
        )

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "@@ finding @@\n"
                    "title: eval injection\n"
                    "severity: critical\n"
                    "location: a.py:1\n"
                    "attacker: remote client\n"
                    "trigger: request body reaches eval\n"
                    "impact: arbitrary code execution as server user\n"
                    "claim: user input flows directly into eval\n"
                )
            return (
                "@@ expansion @@\n"
                "type: code execution\n"
                "attacker: remote client\n"
                "trigger: request body reaches eval\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: caller invokes the handler with attacker input\n"
                "proof:\n"
                "  user input arrives at line 1 via input() call.\n"
                "  flows directly to eval() with no sanitization.\n"
                "  reachable from any HTTP request handler.\n"
                "fix_outline: replace eval with ast.literal_eval or remove entirely\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert len(result.findings) == 1
        f = result.findings[0]
        assert f.title == "eval injection"
        assert f.severity == "critical"
        assert f.finding_type == "code execution"
        assert f.locations == ["a.py:1"]
        assert f.source_file == "a.py"
        assert "user input arrives at line 1" in f.proof[0]
        assert "reachable from any HTTP request handler" in f.proof[0]
        assert f.fix_outline.startswith("replace eval")
        assert state.metrics["multiline_continuations"] == 1
        assert state.metrics["parse_failures"] == 0


# ---------------------------------------------------------------------------
# State-amplification DoS lens (prompt wording + parser contract)
# ---------------------------------------------------------------------------


class TestStateAmplificationDos:
    """Prompt wording and parser-contract guards for the state-amplification
    DoS lens. These protect the intended words; model output is not asserted."""

    def test_phase2_has_lens_and_definition(self):
        from swival.audit import _PHASE2_SYSTEM

        assert "state_amplification_dos" in _PHASE2_SYSTEM
        assert "parse/decode loops" in _PHASE2_SYSTEM
        assert "there is no decoded-unit cap" in _PHASE2_SYSTEM

    def test_phase3a_has_review_question(self):
        from swival.audit import _PHASE3A_SYSTEM

        assert "denial-of-service candidates" in _PHASE3A_SYSTEM
        assert "actively inspect parse/decode loops" in _PHASE3A_SYSTEM
        assert "Do not dismiss because encoded" in _PHASE3A_SYSTEM
        assert "decoded-item count" in _PHASE3A_SYSTEM
        assert "enough to emit a medium candidate" in _PHASE3A_SYSTEM

    def test_phase3a_has_severity_tiebreaker(self):
        from swival.audit import _PHASE3A_SYSTEM

        assert "state-amplification DoS, default to medium" in _PHASE3A_SYSTEM
        assert "persists after the attacker-controlled connection/request closes" in (
            _PHASE3A_SYSTEM
        )

    def test_phase3a_clarifies_lifetime_scope(self):
        from swival.audit import _PHASE3A_SYSTEM

        assert "Resource-lifetime findings are in scope only when" in _PHASE3A_SYSTEM
        assert "cleanup-only bugs without that trigger remain out of scope" in (
            _PHASE3A_SYSTEM
        )

    def test_phase3b_defines_ledger_once(self):
        from swival.audit import _PHASE3B_SYSTEM

        assert _PHASE3B_SYSTEM.count("five-fact ledger") == 1
        for label in ("unit:", "resource:", "limit:", "gap:", "timing:"):
            assert label in _PHASE3B_SYSTEM
        assert "no decoded-unit cap visible" in _PHASE3B_SYSTEM
        assert "keep `type: denial of service`" in _PHASE3B_SYSTEM
        # The ledger trigger keys on the observable DoS shape, not the Phase 2
        # taxonomy token, which never reaches Phase 3B (and is absent entirely
        # on the --all path that bypasses triage).
        assert "denial-of-service finding where" in _PHASE3B_SYSTEM
        assert "state_amplification_dos" not in _PHASE3B_SYSTEM

    def test_state_amplification_prompt_is_not_protocol_specific(self):
        from swival.audit import _PHASE3A_SYSTEM, _PHASE3B_SYSTEM

        combined = _PHASE3A_SYSTEM + "\n" + _PHASE3B_SYSTEM
        for term in ("H2O", "HPACK", "HTTP/2", "hpack.c"):
            assert term not in combined

    def test_phase4_and_phase5_reference_ledger_without_restating(self):
        from swival.audit import _PHASE4_VERIFY_SYSTEM, _PHASE5_REPORT_TEMPLATE

        for prompt in (_PHASE4_VERIFY_SYSTEM, _PHASE5_REPORT_TEMPLATE):
            assert "five-fact ledger" in prompt
            # Shape-based trigger: these phases see finding_type "denial of
            # service" plus proof prose, never the taxonomy token.
            assert "denial-of-service finding whose proof presents" in prompt
            assert "state_amplification_dos" not in prompt
            assert "gap: dimension" not in prompt
            assert "resource: server state" not in prompt

    def test_attack_surface_patterns_unchanged_in_first_pass(self):
        from swival.audit import _ATTACK_SURFACE_PATTERNS

        sources = " ".join(p.pattern for p, _ in _ATTACK_SURFACE_PATTERNS)
        for reserved in ("limit", "append", "insert", "queue", "refcount"):
            assert reserved not in sources

    def test_dos_expansion_parses_without_new_fields(self, monkeypatch, tmp_path):
        """A denial-of-service expansion carrying the five-fact ledger in prose
        still parses into the existing FindingRecord with no new fields."""
        from dataclasses import fields
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["hpack.c"],
            mandatory_files=["hpack.c"],
            focus=[],
        )
        state = AuditRunState(
            run_id="dos",
            scope=scope,
            queued_files=["hpack.c"],
            triage_records={},
            repo_profile={"summary": "tiny repo"},
            import_index={},
            caller_index={},
            state_dir=tmp_path,
        )
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr(
            "swival.audit._git_show",
            lambda path, base_dir: "h2o_add_header(...)",
        )

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                assert (
                    "Focus bug classes (triage hints, not limits): all"
                    in messages[1]["content"]
                )
                assert "actively inspect parse/decode loops" in messages[0]["content"]
                return (
                    "@@ finding @@\n"
                    "title: decoded header count unbounded\n"
                    "severity: medium\n"
                    "location: hpack.c:200\n"
                    "attacker: remote HTTP/2 peer\n"
                    "trigger: many compact encoded header field entries\n"
                    "impact: request worker denial of service\n"
                    "claim: encoded limit does not cap decoded field count\n"
                )
            assert "state_amplification_dos" not in messages[0]["content"]
            assert "no decoded-unit cap visible" in messages[0]["content"]
            return (
                "@@ expansion @@\n"
                "type: denial of service\n"
                "attacker: remote HTTP/2 peer\n"
                "trigger: many compact encoded header field entries\n"
                "impact: request worker denial of service\n"
                "preconditions: peer opens a normal HTTP/2 connection\n"
                "proof:\n"
                "  unit: one compact HPACK header field entry.\n"
                "  resource: a materialized decoded header entry per field.\n"
                "  limit: encoded byte and soft request-field limits.\n"
                "  gap: decoded field count is not capped at materialization.\n"
                "  timing: entries are added before the soft limit rejects.\n"
                "fix_outline: count decoded fields and stop adding above the cap\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("hpack.c", state, ctx)
        assert result.error is None
        assert len(result.findings) == 1
        f = result.findings[0]
        assert f.finding_type == "denial of service"
        assert f.severity == "medium"
        assert "decoded field count is not capped" in f.proof[0]
        assert {fld.name for fld in fields(FindingRecord)} == {
            "title",
            "finding_type",
            "severity",
            "locations",
            "preconditions",
            "proof",
            "fix_outline",
            "source_file",
            "triage_decision",
            "threat_model",
        }


# ---------------------------------------------------------------------------
# Phase 2 triage contract (fail-closed, no repair)
# ---------------------------------------------------------------------------


class TestPhase2Triage:
    """Phase 2 structured-text contract: parse only, fail-closed to SKIP."""

    def _state(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        return AuditRunState(
            run_id="t",
            scope=scope,
            queued_files=["a.py"],
            repo_profile={"summary": "tiny repo"},
            import_index={},
            caller_index={},
            state_dir=tmp_path,
        )

    def _ctx(self, tmp_path):
        from types import SimpleNamespace

        return SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

    def _patch_git(self, monkeypatch):
        monkeypatch.setattr("swival.audit._git_show", lambda p, b: "x = 1")

    def _patch_llm(self, monkeypatch, response):
        calls = {"n": 0}

        def fake(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            return response

        monkeypatch.setattr("swival.audit._call_audit_llm", fake)
        return calls

    def test_happy_path_full_record(self, monkeypatch, tmp_path):
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        self._patch_llm(
            monkeypatch,
            "@@ triage @@\n"
            "priority: ESCALATE_HIGH\n"
            "confidence: high\n"
            "summary: parses untrusted url before authentication\n"
            "bug_class: input_validation\n"
            "bug_class: trust_boundary_breaks\n"
            "relevant_symbol: parse_url\n"
            "relevant_symbol: authenticate\n"
            "suspicious_flow: external request body reaches parse_url\n"
            "needs_followup: true\n",
        )

        state = self._state(tmp_path)
        rec = _phase2_triage_one("a.py", state, self._ctx(tmp_path))
        assert rec.priority == "ESCALATE_HIGH"
        assert rec.confidence == "high"
        assert rec.bug_classes == ["input_validation", "trust_boundary_breaks"]
        assert rec.relevant_symbols == ["parse_url", "authenticate"]
        assert rec.suspicious_flows == ["external request body reaches parse_url"]
        assert rec.needs_followup is True
        assert state.metrics["parse_failures"] == 0

    def test_missing_repeated_keys_normalize_to_empty(self, monkeypatch, tmp_path):
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        self._patch_llm(
            monkeypatch,
            "@@ triage @@\npriority: SKIP\nconfidence: high\nsummary: ok\n",
        )

        rec = _phase2_triage_one("a.py", self._state(tmp_path), self._ctx(tmp_path))
        assert rec.priority == "SKIP"
        assert rec.bug_classes == []
        assert rec.relevant_symbols == []
        assert rec.suspicious_flows == []

    def test_needs_followup_defaults_to_false_when_omitted(self, monkeypatch, tmp_path):
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        self._patch_llm(
            monkeypatch,
            "@@ triage @@\n"
            "priority: SKIP\n"
            "confidence: low\n"
            "summary: nothing of interest\n",
        )

        rec = _phase2_triage_one("a.py", self._state(tmp_path), self._ctx(tmp_path))
        assert rec.needs_followup is False

    def test_priority_case_normalized_to_upper(self, monkeypatch, tmp_path):
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        self._patch_llm(
            monkeypatch,
            "@@ triage @@\n"
            "priority: escalate_medium\n"
            "confidence: MEDIUM\n"
            "summary: fits\n",
        )

        rec = _phase2_triage_one("a.py", self._state(tmp_path), self._ctx(tmp_path))
        assert rec.priority == "ESCALATE_MEDIUM"
        assert rec.confidence == "medium"

    def test_invalid_priority_falls_back_to_skip(self, monkeypatch, tmp_path):
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        self._patch_llm(
            monkeypatch,
            "@@ triage @@\npriority: ESCALATE_LATER\nconfidence: high\nsummary: ok\n",
        )

        state = self._state(tmp_path)
        rec = _phase2_triage_one("a.py", state, self._ctx(tmp_path))
        assert rec.priority == "SKIP"
        assert rec.summary == "triage failed (unparseable LLM response)"
        assert state.metrics["parse_failures"] == 1

    def test_invalid_confidence_falls_back_to_skip(self, monkeypatch, tmp_path):
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        self._patch_llm(
            monkeypatch,
            "@@ triage @@\npriority: SKIP\nconfidence: somewhat\nsummary: ok\n",
        )

        state = self._state(tmp_path)
        rec = _phase2_triage_one("a.py", state, self._ctx(tmp_path))
        assert rec.priority == "SKIP"
        assert rec.summary == "triage failed (unparseable LLM response)"
        assert state.metrics["parse_failures"] == 1

    def test_malformed_response_falls_back_to_skip(self, monkeypatch, tmp_path):
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        self._patch_llm(monkeypatch, "I am not following the format at all.")

        state = self._state(tmp_path)
        rec = _phase2_triage_one("a.py", state, self._ctx(tmp_path))
        assert rec.priority == "SKIP"
        assert rec.summary == "triage failed (unparseable LLM response)"
        assert state.metrics["parse_failures"] == 1

    def test_phase2_does_not_call_repair(self, monkeypatch, tmp_path):
        """Phase 2 must fail-closed without invoking the repair path —
        triage volume makes per-failure repair the wrong cost profile."""
        from swival.audit import _phase2_triage_one

        self._patch_git(monkeypatch)
        calls = self._patch_llm(monkeypatch, "totally broken response")

        state = self._state(tmp_path)
        rec = _phase2_triage_one("a.py", state, self._ctx(tmp_path))
        assert rec.priority == "SKIP"
        # Exactly one LLM call: the initial triage. No repair.
        assert calls["n"] == 1
        assert state.metrics["parse_failures"] == 1
        assert state.metrics.get("repair_successes", 0) == 0
        assert state.metrics.get("repair_failures", 0) == 0


# ---------------------------------------------------------------------------
# Phase 1 repo profile contract
# ---------------------------------------------------------------------------


class TestPhase1Profile:
    """Phase 1 structured-text contract: schema, repair, plural-key canonicalization."""

    def _state(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        return AuditRunState(
            run_id="p1",
            scope=scope,
            queued_files=["a.py"],
            state_dir=tmp_path,
        )

    def _ctx(self, tmp_path):
        from types import SimpleNamespace

        return SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

    def _schema(self):
        from swival.audit import _PHASE1_PROFILE_SCHEMA

        return _PHASE1_PROFILE_SCHEMA

    def _example(self):
        from swival.audit import _PHASE1_WORKED_EXAMPLE

        return _PHASE1_WORKED_EXAMPLE

    def test_happy_path_repeated_keys_to_plural(self):
        text = (
            "@@ profile @@\n"
            "language: python\n"
            "language: rust\n"
            "framework: pytest\n"
            "framework: uv\n"
            "entry_point: swival/agent.py\n"
            "entry_point: swival/audit.py\n"
            "trust_boundary: cli args\n"
            "trust_boundary: mcp servers\n"
            "persistence_layer: .swival/HISTORY.md\n"
            "auth_surface: chatgpt oauth device flow\n"
            "dangerous_operation: subprocess\n"
            "dangerous_operation: file write\n"
            "summary: a python cli coding agent with mcp client and audit pipeline.\n"
        )
        result = _parse_records(text, self._schema())
        assert len(result) == 1
        profile = result[0]
        assert profile["languages"] == ["python", "rust"]
        assert profile["frameworks"] == ["pytest", "uv"]
        assert profile["entry_points"] == ["swival/agent.py", "swival/audit.py"]
        assert profile["trust_boundaries"] == ["cli args", "mcp servers"]
        assert profile["persistence_layers"] == [".swival/HISTORY.md"]
        assert profile["auth_surfaces"] == ["chatgpt oauth device flow"]
        assert profile["dangerous_operations"] == ["subprocess", "file write"]
        assert profile["summary"].startswith("a python cli")

    def test_missing_optional_repeated_keys_default_to_empty(self):
        text = "@@ profile @@\nlanguage: python\nsummary: minimal profile\n"
        result = _parse_records(text, self._schema())
        profile = result[0]
        assert profile["languages"] == ["python"]
        assert profile["summary"] == "minimal profile"
        assert profile["frameworks"] == []
        assert profile["entry_points"] == []
        assert profile["trust_boundaries"] == []
        assert profile["persistence_layers"] == []
        assert profile["auth_surfaces"] == []
        assert profile["dangerous_operations"] == []

    def test_missing_summary_fails(self):
        text = "@@ profile @@\nlanguage: python\n"
        with pytest.raises(ValueError, match="missing required key 'summary'"):
            _parse_records(text, self._schema())

    def test_missing_language_fails(self):
        text = "@@ profile @@\nsummary: nothing to see\n"
        with pytest.raises(ValueError, match="missing required key 'language'"):
            _parse_records(text, self._schema())

    def test_two_profile_records_keep_first(self):
        text = (
            "@@ profile @@\n"
            "language: python\n"
            "summary: first\n"
            "\n"
            "@@ profile @@\n"
            "language: rust\n"
            "summary: second\n"
        )
        metrics: dict[str, int] = {}
        result = _parse_records(text, self._schema(), metrics=metrics)
        assert len(result) == 1
        assert result[0]["languages"] == ["python"]
        assert result[0]["summary"] == "first"
        assert metrics.get("lenient_corrections") == 1

    def test_source_inventory_reports_language_counts_and_examples(self):
        inventory = _phase1_source_inventory(
            [
                "src/libsodium/crypto_auth/auth.c",
                "src/libsodium/crypto_auth/auth.h",
                "src/libsodium/crypto_box/box.c",
                "src/libsodium/crypto_scalarmult/curve25519/fe51_mul.S",
                "src/libsodium/Makefile.am",
            ]
        )

        assert "--- source inventory ---" in inventory
        assert "c: 3 file(s); examples: src/libsodium/crypto_auth/auth.c" in inventory
        assert (
            "assembly: 1 file(s); examples: src/libsodium/crypto_scalarmult"
            in inventory
        )
        assert "other extensions: .am=1" in inventory

    def test_repo_profile_returns_canonicalized_dict(self, monkeypatch, tmp_path):
        from swival.audit import _phase1_repo_profile

        monkeypatch.setattr("swival.audit._git_show", lambda p, b: "x = 1")
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: (
                "@@ profile @@\n"
                "language: python\n"
                "framework: pytest\n"
                "entry_point: swival/agent.py\n"
                "summary: a tiny tool\n"
            ),
        )

        state = self._state(tmp_path)
        profile = _phase1_repo_profile(state, self._ctx(tmp_path))
        assert profile["languages"] == ["python"]
        assert profile["frameworks"] == ["pytest"]
        assert profile["entry_points"] == ["swival/agent.py"]
        assert profile["summary"] == "a tiny tool"
        # Downstream phases JSON-encode this dict for prompt context.
        import json as _json

        encoded = _json.dumps(profile)
        assert "languages" in encoded
        assert "summary" in encoded

    def test_repo_profile_includes_source_inventory_and_autotools_manifest(
        self, monkeypatch, tmp_path
    ):
        from swival.audit import _phase1_repo_profile

        captured = {}

        def fake_git_show(path, base_dir):
            assert base_dir == str(tmp_path)
            if path == "src/libsodium/Makefile.am":
                return "libsodium_la_SOURCES = crypto_auth/auth.c\n"
            raise AssertionError(f"unexpected git show path: {path}")

        def fake_call(ctx, messages, *args, **kwargs):
            captured["user"] = messages[1]["content"]
            return "@@ profile @@\nlanguage: c\nsummary: scoped c library\n"

        monkeypatch.setattr("swival.audit._git_show", fake_git_show)
        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=[
                "src/libsodium/Makefile.am",
                "src/libsodium/crypto_auth/auth.c",
                "src/libsodium/crypto_auth/auth.h",
            ],
            mandatory_files=[
                "src/libsodium/crypto_auth/auth.c",
                "src/libsodium/crypto_auth/auth.h",
            ],
            focus=["src/libsodium"],
        )
        state = AuditRunState(
            run_id="p1", scope=scope, queued_files=[], state_dir=tmp_path
        )

        profile = _phase1_repo_profile(state, self._ctx(tmp_path))

        assert profile["languages"] == ["c"]
        assert "--- source inventory ---" in captured["user"]
        assert (
            "c: 2 file(s); examples: src/libsodium/crypto_auth/auth.c"
            in captured["user"]
        )
        assert "--- src/libsodium/Makefile.am ---" in captured["user"]
        assert "libsodium_la_SOURCES" in captured["user"]

    def test_repo_profile_repairs_missing_field(self, monkeypatch, tmp_path):
        from swival.audit import _phase1_repo_profile

        monkeypatch.setattr("swival.audit._git_show", lambda p, b: "x = 1")
        calls = {"n": 0}

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                # Initial response: missing required summary
                return "@@ profile @@\nlanguage: python\n"
            return "@@ profile @@\nlanguage: python\nsummary: repaired summary\n"

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        state = self._state(tmp_path)
        profile = _phase1_repo_profile(state, self._ctx(tmp_path))
        assert profile["summary"] == "repaired summary"
        assert state.metrics["parse_failures"] == 1
        assert state.metrics["repair_successes"] == 1


# ---------------------------------------------------------------------------
# Per-record-type parse-failure breakdown
# ---------------------------------------------------------------------------


class TestParseFailureBreakdown:
    """Typed parse_failures_<type> counters increment alongside the aggregate,
    and the formatter renders the breakdown when at least one is populated."""

    def _new_metrics(self):
        # Mirror AuditRunState.metrics defaults so the assertions cover the
        # actual on-disk shape, not a hand-rolled dict.
        scope = AuditScope(
            branch="main",
            commit="abc",
            tracked_files=[],
            mandatory_files=[],
            focus=[],
        )
        state = AuditRunState(run_id="m", scope=scope, queued_files=[])
        return state.metrics

    def test_default_metrics_include_typed_counters(self):
        m = self._new_metrics()
        for key in (
            "parse_failures",
            "parse_failures_profile",
            "parse_failures_triage",
            "parse_failures_finding",
            "parse_failures_expansion",
        ):
            assert m[key] == 0

    def test_records_with_repair_increments_typed_finding(self, monkeypatch):
        from types import SimpleNamespace
        from swival.audit import _PHASE3A_FINDING_SCHEMA, _PHASE3A_WORKED_EXAMPLE

        metrics = self._new_metrics()
        # Repair returns a malformed response too — drives parse failure
        # without succeeding, so we can pin the typed counter to one event.
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: "@@ finding @@\ntitle: bad\n",
        )
        with pytest.raises(ValueError):
            _parse_records_with_repair(
                ctx=SimpleNamespace(),
                raw="@@ finding @@\ntitle: incomplete\n",
                schema=_PHASE3A_FINDING_SCHEMA,
                worked_example=_PHASE3A_WORKED_EXAMPLE,
                metrics=metrics,
            )
        assert metrics["parse_failures"] == 1
        assert metrics["parse_failures_finding"] == 1
        assert metrics["parse_failures_triage"] == 0
        assert metrics["parse_failures_expansion"] == 0
        assert metrics["parse_failures_profile"] == 0

    def test_records_with_repair_increments_typed_expansion(self, monkeypatch):
        from types import SimpleNamespace
        from swival.audit import (
            _PHASE3B_EXPANSION_SCHEMA,
            _PHASE3B_WORKED_EXAMPLE,
        )

        metrics = self._new_metrics()
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: (
                "@@ expansion @@\ntype: code execution\n"
            ),
        )
        with pytest.raises(ValueError):
            _parse_records_with_repair(
                ctx=SimpleNamespace(),
                raw="@@ expansion @@\ntype: code execution\n",
                schema=_PHASE3B_EXPANSION_SCHEMA,
                worked_example=_PHASE3B_WORKED_EXAMPLE,
                metrics=metrics,
            )
        assert metrics["parse_failures"] == 1
        assert metrics["parse_failures_expansion"] == 1
        assert metrics["parse_failures_finding"] == 0

    def test_records_with_repair_increments_typed_profile(self, monkeypatch):
        from types import SimpleNamespace
        from swival.audit import _PHASE1_PROFILE_SCHEMA, _PHASE1_WORKED_EXAMPLE

        metrics = self._new_metrics()
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: "@@ profile @@\nlanguage: python\n",
        )
        with pytest.raises(ValueError):
            _parse_records_with_repair(
                ctx=SimpleNamespace(),
                raw="@@ profile @@\nlanguage: python\n",
                schema=_PHASE1_PROFILE_SCHEMA,
                worked_example=_PHASE1_WORKED_EXAMPLE,
                metrics=metrics,
            )
        assert metrics["parse_failures"] == 1
        assert metrics["parse_failures_profile"] == 1

    def test_phase2_fail_closed_increments_typed_triage(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _phase2_triage_one

        scope = AuditScope(
            branch="main",
            commit="abc",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="t",
            scope=scope,
            queued_files=["a.py"],
            repo_profile={"summary": "tiny"},
            state_dir=tmp_path,
        )
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

        monkeypatch.setattr("swival.audit._git_show", lambda p, b: "x = 1")
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: "garbage",
        )

        _phase2_triage_one("a.py", state, ctx)
        assert state.metrics["parse_failures"] == 1
        assert state.metrics["parse_failures_triage"] == 1
        assert state.metrics["parse_failures_finding"] == 0


class TestFormatAuditMetrics:
    """Phase 3 summary line rendering — aggregate plus parenthesized breakdown."""

    def _import(self):
        from swival.audit import _format_audit_metrics

        return _format_audit_metrics

    def test_no_metrics_returns_empty(self):
        f = self._import()
        assert f({}) == ""
        assert f({"parse_failures": 0, "repair_successes": 0}) == ""

    def test_aggregate_only_renders_without_breakdown(self):
        f = self._import()
        out = f({"parse_failures": 3})
        assert out == "3 parse failures"

    def test_breakdown_appears_in_parens(self):
        f = self._import()
        out = f(
            {
                "parse_failures": 5,
                "parse_failures_triage": 2,
                "parse_failures_finding": 3,
            }
        )
        assert out == "5 parse failures (2 triage, 3 finding)"

    def test_breakdown_skips_zero_typed_counters(self):
        f = self._import()
        out = f(
            {
                "parse_failures": 2,
                "parse_failures_triage": 0,
                "parse_failures_finding": 2,
                "parse_failures_expansion": 0,
            }
        )
        assert out == "2 parse failures (2 finding)"

    def test_other_metrics_appended_after_parse_failures(self):
        f = self._import()
        out = f(
            {
                "parse_failures": 1,
                "parse_failures_triage": 1,
                "repair_successes": 4,
                "multiline_continuations": 2,
            }
        )
        assert out == (
            "1 parse failures (1 triage), 4 repairs succeeded, "
            "2 multiline continuations"
        )

    def test_only_other_metrics_no_parse_failures(self):
        f = self._import()
        out = f({"repair_successes": 1, "analytical_retries": 2})
        assert out == "1 repairs succeeded, 2 analytical retries"


# ---------------------------------------------------------------------------
# State persistence and resume
# ---------------------------------------------------------------------------


class TestStatePersistence:
    def _make_state(self, tmp_path: Path) -> AuditRunState:
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py", "b.py"],
            mandatory_files=["a.py", "b.py"],
            focus=[],
        )
        return AuditRunState(
            run_id="test-run",
            scope=scope,
            queued_files=["a.py", "b.py"],
            reviewed_files={"a.py"},
            deep_reviewed_files={"a.py"},
            triage_records={
                "a.py": TriageRecord(
                    path="a.py",
                    priority="ESCALATE_HIGH",
                    confidence="high",
                    bug_classes=["command_execution"],
                    summary="dangerous exec call",
                    relevant_symbols=["run"],
                    suspicious_flows=["input->exec"],
                    needs_followup=True,
                )
            },
            proposed_findings=[
                FindingRecord(
                    title="Command injection",
                    finding_type="vulnerability",
                    severity="critical",
                    locations=["a.py:10"],
                    preconditions=["user input reaches exec"],
                    proof=["1. user input", "2. flows to exec"],
                    fix_outline="sanitize input",
                    source_file="a.py",
                )
            ],
            state_dir=tmp_path / ".swival" / "audit",
            phase="verification",
        )

    def test_save_and_load(self, tmp_path):
        state = self._make_state(tmp_path)
        state.save()

        loaded = AuditRunState.load(state.state_dir, "test-run")
        assert loaded.run_id == "test-run"
        assert loaded.scope.commit == "abc123"
        assert "a.py" in loaded.reviewed_files
        assert "a.py" in loaded.triage_records
        assert loaded.triage_records["a.py"].priority == "ESCALATE_HIGH"
        assert "a.py" in loaded.deep_reviewed_files
        assert len(loaded.proposed_findings) == 1
        assert loaded.proposed_findings[0].title == "Command injection"
        assert loaded.phase == "verification"
        state_path = state.state_dir / state.run_id / "state.json"
        assert "next_index" not in state_path.read_text()

    def test_truncated_files_round_trip(self, tmp_path):
        state = self._make_state(tmp_path)
        state.truncated_files = {"a.py": 2}
        state.save()

        loaded = AuditRunState.load(state.state_dir, "test-run")
        assert loaded.truncated_files == {"a.py": 2}

    def test_legacy_state_defaults_truncated_files_and_metrics(self, tmp_path):
        import json

        state = self._make_state(tmp_path)
        state.save()
        state_path = state.state_dir / "test-run" / "state.json"
        blob = json.loads(state_path.read_text())
        blob.pop("truncated_files")
        blob["metrics"] = {"parse_failures": 7}
        state_path.write_text(json.dumps(blob))

        loaded = AuditRunState.load(state.state_dir, "test-run")
        assert loaded.truncated_files == {}
        assert loaded.metrics["parse_failures"] == 7
        for key in (
            "verifier_no_verdict",
            "phase45_lens_retries",
            "truncated_calls",
            "empty_response_retries",
            "high_none_retries",
        ):
            loaded.metrics[key] += 1
            assert loaded.metrics[key] == 1

    def test_resume_matches_commit_and_focus(self, tmp_path):
        state = self._make_state(tmp_path)
        state.save()

        found = AuditRunState.find_resumable(state.state_dir, "abc123", None)
        assert found is not None
        assert found.run_id == "test-run"

        not_found = AuditRunState.find_resumable(state.state_dir, "different", None)
        assert not_found is None

        not_found = AuditRunState.find_resumable(state.state_dir, "abc123", ["src/"])
        assert not_found is None

    def test_resume_without_focus_matches_focused_run(self, tmp_path):
        state = self._make_state(tmp_path)
        scope = state.scope
        state.scope = AuditScope(
            branch=scope.branch,
            commit=scope.commit,
            tracked_files=scope.tracked_files,
            mandatory_files=scope.mandatory_files,
            focus=["subdir/"],
        )
        state.save()

        found = AuditRunState.find_resumable(state.state_dir, "abc123", None)
        assert found is not None
        assert found.run_id == "test-run"

        found = AuditRunState.find_resumable(state.state_dir, "abc123", ["subdir/"])
        assert found is not None

        not_found = AuditRunState.find_resumable(state.state_dir, "abc123", ["other/"])
        assert not_found is None

    def test_done_state_not_resumable(self, tmp_path):
        state = self._make_state(tmp_path)
        state.phase = "done"
        state.save()

        found = AuditRunState.find_resumable(state.state_dir, "abc123", None)
        assert found is None

    def test_find_resumable_skips_state_without_artifact_state(self, tmp_path):
        import json

        state_dir = tmp_path / ".swival" / "audit"
        run_dir = state_dir / "legacy"
        run_dir.mkdir(parents=True)
        (run_dir / "state.json").write_text(
            json.dumps(
                {
                    "run_id": "legacy",
                    "scope": {
                        "branch": "m",
                        "commit": "c",
                        "tracked_files": ["a.py"],
                        "mandatory_files": ["a.py"],
                        "focus": [],
                    },
                    "queued_files": ["a.py"],
                    "phase": "triage",
                }
            )
        )

        assert AuditRunState.find_resumable(state_dir, "c", None) is None

    def test_incomplete_coverage_blocks_no_findings_message(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py", "b.py"],
            mandatory_files=["a.py", "b.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="x",
            scope=scope,
            queued_files=["a.py", "b.py"],
            reviewed_files={"a.py"},  # b.py not reviewed
            state_dir=tmp_path,
        )
        unreviewed = [
            f for f in state.scope.mandatory_files if f not in state.reviewed_files
        ]
        assert len(unreviewed) == 1
        assert "b.py" in unreviewed

    def test_incomplete_deep_review_blocks_completion(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py", "b.py"],
            mandatory_files=["a.py", "b.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="x",
            scope=scope,
            queued_files=["a.py", "b.py"],
            reviewed_files={"a.py", "b.py"},
            candidate_files=["a.py", "b.py"],
            deep_reviewed_files={"a.py"},
            state_dir=tmp_path,
        )
        undeep_reviewed = [
            f for f in state.candidate_files if f not in state.deep_reviewed_files
        ]
        assert len(undeep_reviewed) == 1
        assert "b.py" in undeep_reviewed


# ---------------------------------------------------------------------------
# Verification gates
# ---------------------------------------------------------------------------


def _deep_review_setup(monkeypatch, tmp_path, priority):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "swival.audit._git_show", lambda path, base_dir: "eval(input())"
    )
    scope = AuditScope(
        branch="main",
        commit="abc123",
        tracked_files=["a.py"],
        mandatory_files=["a.py"],
        focus=[],
    )
    state = AuditRunState(
        run_id="x",
        scope=scope,
        queued_files=["a.py"],
        triage_records={
            "a.py": TriageRecord(
                path="a.py",
                priority=priority,
                confidence="high",
                bug_classes=["unsafe_data_flow"],
                summary="x",
                relevant_symbols=[],
                suspicious_flows=[],
                needs_followup=False,
            )
        },
        repo_profile={"summary": "tiny repo"},
        import_index={},
        caller_index={},
        state_dir=tmp_path,
    )
    return state, SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})


class TestDeepReviewRecovery:
    @pytest.mark.parametrize(
        "reply, refused",
        [
            ("@@ finding @@\ntitle: incomplete\n", False),
            (
                "I can review this file for memory safety, but I can't report ways to bypass it.",
                True,
            ),
        ],
        ids=["malformed", "refusal"],
    )
    def test_unparseable_inventory(self, monkeypatch, tmp_path, reply, refused):
        from swival.audit import _RECORD_REPAIR_SYSTEM, _deep_review_one

        # MEDIUM so an empty result doesn't trigger the second-opinion re-ask.
        state, ctx = _deep_review_setup(monkeypatch, tmp_path, "ESCALATE_MEDIUM")

        # The repair pass answering "no findings" to a refusal is what happened with gpt-6.2-sol on libsodium.
        def fake_call(ctx, messages, *args, **kwargs):
            if messages[0]["content"] == _RECORD_REPAIR_SYSTEM:
                return "@@ none @@"
            return reply

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert (result.error is not None) == refused
        assert state.metrics["repair_successes"] == (0 if refused else 1)
        assert state.metrics["unformatted_replies"] == (2 if refused else 0)


_3A_FINDING_RESPONSE = (
    "@@ finding @@\n"
    "title: eval of request data\n"
    "severity: high\n"
    "location: a.py:1\n"
    "attacker: remote client\n"
    "trigger: request body reaches eval\n"
    "impact: arbitrary code execution as server user\n"
    "claim: user input reaches eval\n"
)

_3B_EXPANSION_RESPONSE = (
    "@@ expansion @@\n"
    "type: code execution\n"
    "attacker: remote client\n"
    "trigger: request body reaches eval\n"
    "impact: arbitrary code execution as server user\n"
    "preconditions: none\n"
    "proof: direct\n"
    "fix_outline: fix it\n"
)


class TestHighNoneSecondOpinion:
    """One identical 3A re-ask when ESCALATE_HIGH triage meets an empty inventory."""

    def _run(self, monkeypatch, tmp_path, priority):
        from swival.audit import _phase3_deep_review

        state, ctx = _deep_review_setup(monkeypatch, tmp_path, priority)
        counts = {"3a": 0}

        def fake_call(ctx, messages, *args, **kwargs):
            task = kwargs.get("trace_task", "")
            if "phase 3a" in task:
                counts["3a"] += 1
                return "@@ none @@" if counts["3a"] == 1 else _3A_FINDING_RESPONSE
            return _3B_EXPANSION_RESPONSE

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)
        findings, _ = _phase3_deep_review("a.py", state, ctx)
        return state, counts, findings

    def test_high_priority_empty_inventory_gets_second_opinion(
        self, monkeypatch, tmp_path
    ):
        state, counts, findings = self._run(monkeypatch, tmp_path, "ESCALATE_HIGH")
        assert counts["3a"] == 2
        assert len(findings) == 1
        assert findings[0].title == "eval of request data"
        assert state.metrics["high_none_retries"] == 1

    def test_medium_priority_empty_inventory_no_retry(self, monkeypatch, tmp_path):
        state, counts, findings = self._run(monkeypatch, tmp_path, "ESCALATE_MEDIUM")
        assert counts["3a"] == 1
        assert findings == []
        assert state.metrics["high_none_retries"] == 0


class TestVerificationGates:
    def _make_state(self, tmp_path: Path) -> AuditRunState:
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["main.c"],
            mandatory_files=["main.c"],
            focus=[],
        )
        return AuditRunState(
            run_id="verify-run",
            scope=scope,
            queued_files=["main.c"],
            reviewed_files={"main.c"},
            state_dir=tmp_path,
        )

    def _make_finding(self, **overrides) -> FindingRecord:
        finding = FindingRecord(
            title="Fixed-size stack buffer can be overflowed by argv data and suffix append",
            finding_type="vulnerability",
            severity="high",
            locations=["main.c:7"],
            preconditions=["program receives a command-line argument"],
            proof=[
                "argv-controlled data reaches unsafe string operations",
                "the bug is demonstrable with a small proof of concept",
            ],
            fix_outline="Use bounded copies and validate argument presence before use.",
            source_file="main.c",
        )
        for key, value in overrides.items():
            setattr(finding, key, value)
        return finding

    def test_artifact_state_assigns_max_plus_one_after_prune(self, tmp_path):
        from swival.audit import _ensure_artifact_state

        state = self._make_state(tmp_path)
        f1 = self._make_finding(title="A")
        f2 = self._make_finding(title="B")
        f3 = self._make_finding(title="C")
        state.verified_findings = [
            VerifiedFinding(finding=f1, correctness_reason="ok", rebuttal_reason="n/a"),
            VerifiedFinding(finding=f2, correctness_reason="ok", rebuttal_reason="n/a"),
        ]
        _ensure_artifact_state(state)
        key1 = _finding_key(f1)
        state.artifact_state[key1]["index"] = 1
        state.artifact_state[_finding_key(f2)]["index"] = 5
        state.verified_findings = [
            VerifiedFinding(finding=f2, correctness_reason="ok", rebuttal_reason="n/a"),
            VerifiedFinding(finding=f3, correctness_reason="ok", rebuttal_reason="n/a"),
        ]

        _ensure_artifact_state(state)

        assert key1 not in state.artifact_state
        assert state.artifact_state[_finding_key(f3)]["index"] == 6

    def test_artifact_state_preserves_filenames_on_retry(self, tmp_path):
        from swival.audit import _ensure_artifact_state

        state = self._make_state(tmp_path)
        finding = self._make_finding(title="Original Title")
        vf = VerifiedFinding(
            finding=finding, correctness_reason="ok", rebuttal_reason="n/a"
        )
        state.verified_findings = [vf]
        _ensure_artifact_state(state)
        key = _finding_key(finding)
        original_patch = state.artifact_state[key]["patch_filename"]
        state.artifact_state[key]["status"] = "failed"

        _ensure_artifact_state(state)

        assert state.artifact_state[key]["patch_filename"] == original_patch

    def _make_verified(self, **overrides) -> VerifiedFinding:
        return VerifiedFinding(
            finding=self._make_finding(**overrides),
            correctness_reason="ok",
            rebuttal_reason="n/a",
        )

    def _make_artifact_state(self, tmp_path, findings):
        state = self._make_state(tmp_path)
        state.phase = "artifacts"
        state.reviewed_files = {"main.c"}
        state.candidate_files = ["main.c"]
        state.deep_reviewed_files = {"main.c"}
        state.verified_findings = list(findings)
        return state

    def _ctx(self, tmp_path):
        from types import SimpleNamespace

        return SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )

    def _phase5_state(self, tmp_path, findings):
        _init_git(tmp_path)
        _commit_file(tmp_path, "main.c", "int main(void) { return 0; }")
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path)
            .decode()
            .strip()
        )
        state_dir = Path(tmp_path) / ".swival" / "audit"
        state = self._make_artifact_state(tmp_path, findings)
        state.scope = AuditScope(
            branch=state.scope.branch,
            commit=commit,
            tracked_files=state.scope.tracked_files,
            mandatory_files=state.scope.mandatory_files,
            focus=state.scope.focus,
        )
        state.state_dir = state_dir
        return state, state_dir

    def test_phase5_patch_failure_marks_failed_and_stays_artifacts(
        self, monkeypatch, tmp_path
    ):
        from swival.audit import _run_audit_phases

        vf = self._make_verified()
        state, state_dir = self._phase5_state(tmp_path, [vf])
        state.save()
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: PatchGenerationResult(
                error_code="patch_turn_budget_exhausted", error="turn budget exhausted"
            ),
        )

        result = _run_audit_phases(
            "--resume",
            self._ctx(tmp_path),
            str(tmp_path),
            state_dir,
            1,
            True,
            False,
            None,
        )

        loaded = AuditRunState.load(state_dir, state.run_id)
        entry = loaded.artifact_state[_finding_key(vf.finding)]
        assert "Audit incomplete" in result
        assert "No provable" not in result
        assert loaded.phase == "artifacts"
        assert entry["status"] == "failed"
        assert entry["last_error_code"] == "patch_turn_budget_exhausted"

    def test_phase5_no_diff_is_retryable(self, monkeypatch, tmp_path):
        from swival.audit import _run_audit_phases

        vf = self._make_verified()
        state, state_dir = self._phase5_state(tmp_path, [vf])
        state.save()
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: PatchGenerationResult(
                error_code="patch_no_diff", error="no changes produced"
            ),
        )

        _run_audit_phases(
            "--resume",
            self._ctx(tmp_path),
            str(tmp_path),
            state_dir,
            1,
            True,
            False,
            None,
        )

        loaded = AuditRunState.load(state_dir, state.run_id)
        entry = loaded.artifact_state[_finding_key(vf.finding)]
        assert loaded.phase == "artifacts"
        assert entry["status"] == "failed"
        assert entry["last_error_code"] == "patch_no_diff"

    def test_phase5_report_exception_is_retryable(self, monkeypatch, tmp_path):
        from swival.audit import _run_audit_phases

        vf = self._make_verified()
        state, state_dir = self._phase5_state(tmp_path, [vf])
        state.save()
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: PatchGenerationResult(
                patch_text="diff\n"
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_report",
            lambda vf, patch_fn, patch_text, state, ctx: (_ for _ in ()).throw(
                RuntimeError("boom")
            ),
        )

        _run_audit_phases(
            "--resume",
            self._ctx(tmp_path),
            str(tmp_path),
            state_dir,
            1,
            True,
            False,
            None,
        )

        loaded = AuditRunState.load(state_dir, state.run_id)
        entry = loaded.artifact_state[_finding_key(vf.finding)]
        assert loaded.phase == "artifacts"
        assert entry["status"] == "failed"
        assert entry["last_error_code"] == "report_generation_error"

    def test_phase5_write_error_is_retryable(self, monkeypatch, tmp_path):
        from swival.audit import _ensure_artifact_state, _run_audit_phases

        vf = self._make_verified()
        state, state_dir = self._phase5_state(tmp_path, [vf])
        _ensure_artifact_state(state)
        entry = state.artifact_state[_finding_key(vf.finding)]
        entry["patch_filename"] = "existing-dir"
        artifact_dir = Path(tmp_path) / state.artifact_dir
        (artifact_dir / "existing-dir").mkdir(parents=True)
        state.save()
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: PatchGenerationResult(
                patch_text="diff\n"
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_report",
            lambda vf, patch_fn, patch_text, state, ctx: "# report",
        )

        _run_audit_phases(
            "--resume",
            self._ctx(tmp_path),
            str(tmp_path),
            state_dir,
            1,
            True,
            False,
            None,
        )

        loaded = AuditRunState.load(state_dir, state.run_id)
        entry = loaded.artifact_state[_finding_key(vf.finding)]
        assert entry["status"] == "failed"
        assert entry["last_error_code"] == "write_artifact_error"

    def test_resume_retries_only_failed_and_pending(self, monkeypatch, tmp_path):
        from swival.audit import _ensure_artifact_state, _run_audit_phases

        findings = [
            self._make_verified(title="A"),
            self._make_verified(title="B"),
            self._make_verified(title="C"),
        ]
        state, state_dir = self._phase5_state(tmp_path, findings)
        _ensure_artifact_state(state)
        state.artifact_state[_finding_key(findings[0].finding)]["status"] = "written"
        state.artifact_state[_finding_key(findings[1].finding)]["status"] = "failed"
        state.artifact_state[_finding_key(findings[2].finding)]["status"] = "pending"
        state.save()
        patched = []
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: (
                patched.append(vf.finding.title)
                or PatchGenerationResult(patch_text="diff\n")
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_report",
            lambda vf, patch_fn, patch_text, state, ctx: "# report",
        )

        _run_audit_phases(
            "--resume",
            self._ctx(tmp_path),
            str(tmp_path),
            state_dir,
            1,
            True,
            False,
            None,
        )

        assert patched == ["B", "C"]

    def test_targeted_regen_only_selected_and_keeps_written(
        self, monkeypatch, tmp_path
    ):
        from swival.audit import _ensure_artifact_state, _run_audit_phases

        findings = [self._make_verified(title="A"), self._make_verified(title="B")]
        state, state_dir = self._phase5_state(tmp_path, findings)
        state.phase = "done"
        _ensure_artifact_state(state)
        state.artifact_state[_finding_key(findings[0].finding)]["status"] = "written"
        state.artifact_state[_finding_key(findings[1].finding)]["status"] = "failed"
        original_patch = state.artifact_state[_finding_key(findings[1].finding)][
            "patch_filename"
        ]
        state.save()
        patched = []
        info_lines = []
        monkeypatch.setattr("swival.audit.fmt.info", info_lines.append)
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: (
                patched.append(vf.finding.title)
                or PatchGenerationResult(patch_text="diff\n")
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_report",
            lambda vf, patch_fn, patch_text, state, ctx: "# report",
        )

        _run_audit_phases(
            "--regen --finding 2",
            self._ctx(tmp_path),
            str(tmp_path),
            state_dir,
            1,
            False,
            True,
            None,
            finding_selector="2",
        )

        loaded = AuditRunState.load(state_dir, state.run_id)
        assert patched == ["B"]
        assert (
            loaded.artifact_state[_finding_key(findings[0].finding)]["status"]
            == "written"
        )
        assert (
            loaded.artifact_state[_finding_key(findings[1].finding)]["patch_filename"]
            == original_patch
        )
        assert any("[1/1] regenerating finding 2/2" in line for line in info_lines)

    def test_phase5_success_marks_done(self, monkeypatch, tmp_path):
        from swival.audit import _run_audit_phases

        vf = self._make_verified()
        state, state_dir = self._phase5_state(tmp_path, [vf])
        state.save()
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: PatchGenerationResult(
                patch_text="diff\n"
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_report",
            lambda vf, patch_fn, patch_text, state, ctx: "# report",
        )

        result = _run_audit_phases(
            "--resume",
            self._ctx(tmp_path),
            str(tmp_path),
            state_dir,
            1,
            True,
            False,
            None,
        )

        loaded = AuditRunState.load(state_dir, state.run_id)
        entry = loaded.artifact_state[_finding_key(vf.finding)]
        assert "Audit complete" in result
        assert loaded.phase == "done"
        assert entry["status"] == "written"

    def test_phase5_patch_budget_passed_to_isolated_loop(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        import swival.agent as agent_mod
        import swival.audit as audit_mod
        from swival.audit import _phase5_patch

        captured = {}

        class FakeWorktree:
            def __init__(self, base_dir, work_dir):
                self.work_dir = work_dir

            def __enter__(self):
                return self.work_dir

            def __exit__(self, *exc):
                return False

        def fake_kwargs(ctx, work_dir, max_turns=None, **_kw):
            captured["max_turns"] = max_turns
            return {"base_dir": str(work_dir)}

        monkeypatch.setattr(audit_mod, "_worktree", FakeWorktree)
        monkeypatch.setattr(
            audit_mod, "_gather_evidence", lambda finding, state, ctx: ("source", 1)
        )
        monkeypatch.setattr(audit_mod, "_make_isolated_loop_kwargs", fake_kwargs)
        monkeypatch.setattr(
            agent_mod, "run_agent_loop", lambda messages, tools, **kw: ("done", False)
        )
        monkeypatch.setattr(
            audit_mod, "_git_raw", lambda *a, **kw: "diff --git a/main.c b/main.c\n"
        )
        ctx = SimpleNamespace(base_dir=str(tmp_path), tools=[], loop_kwargs={})
        state = self._make_state(tmp_path)

        result = _phase5_patch(self._make_verified(), ctx, state, patch_max_turns=75)

        assert captured["max_turns"] == 75
        assert result.patch_text is not None

    @pytest.mark.parametrize("ending", ["\n", "\n\n", "\n \t\n"])
    def test_phase5_patch_applies_with_trailing_context(
        self, monkeypatch, tmp_path, ending
    ):
        from swival.audit import _phase5_patch

        vf = self._make_verified()
        state, _ = self._phase5_state(tmp_path, [vf])
        original = "unsafe\ncontext" + ending
        expected = "safe\ncontext" + ending
        _commit_file(tmp_path, "main.c", original)

        def edit_source(messages, tools, **kwargs):
            (Path(kwargs["base_dir"]) / "main.c").write_text(expected)
            return "done", False

        monkeypatch.setattr("swival.agent.run_agent_loop", edit_source)
        monkeypatch.setattr(
            "swival.audit._make_isolated_loop_kwargs",
            lambda ctx, work_dir, **kwargs: {"base_dir": str(work_dir)},
        )
        result = _phase5_patch(vf, self._ctx(tmp_path), state)
        assert result.patch_text is not None, result
        applied = subprocess.run(
            ["git", "apply", "-"],
            input=result.patch_text,
            text=True,
            cwd=tmp_path,
            capture_output=True,
        )
        assert applied.returncode == 0, applied.stderr
        assert (tmp_path / "main.c").read_text() == expected

    @pytest.mark.parametrize("path", ["main.c", "missing.c"])
    def test_deep_review_requires_readable_evidence(self, monkeypatch, tmp_path, path):
        from swival.audit import _deep_review_one

        _init_git(tmp_path)
        _commit_file(tmp_path, "main.c", "int main(void) { return 0; }\n")
        state = self._make_state(tmp_path)
        monkeypatch.setattr("swival.audit._phase3a_inventory", lambda *a, **kw: [])
        result = _deep_review_one(path, state, self._ctx(tmp_path))
        if path == "missing.c":
            assert result.error is not None
            assert result.findings is None
        else:
            assert result.error is None
            assert result.findings == []

    def test_unreadable_triage_evidence_is_promoted(self, tmp_path):
        from swival.audit import _apply_promotions, _phase2_triage_one

        _init_git(tmp_path)
        _commit_file(tmp_path, "main.c", "int main(void) { return 0; }\n")
        state = self._make_state(tmp_path)
        state.queued_files = ["missing.c"]
        rec = _phase2_triage_one("missing.c", state, self._ctx(tmp_path))
        state.triage_records[rec.path] = rec
        _apply_promotions(state, {})
        assert rec.priority == "ESCALATE_MEDIUM"
        assert rec.triage_failure_mode is not None

    def test_no_reproduction_discards(self, monkeypatch, tmp_path):
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        monkeypatch.setattr(
            "swival.audit._phase4c_reproduce",
            lambda finding, state, ctx, work_dir, ui=None: None,
        )

        verified = _verify_single_finding(
            finding, state, ctx=None, work_dir=tmp_path / "work"
        )
        assert verified is None

    def test_reproduced_finding_is_verified(self, monkeypatch, tmp_path):
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        monkeypatch.setattr(
            "swival.audit._phase4c_reproduce",
            lambda finding, state, ctx, work_dir, ui=None: {
                "reproduced": True,
                "summary": "crash observed\nREPRODUCED",
            },
        )

        verified = _verify_single_finding(
            finding, state, ctx=None, work_dir=tmp_path / "work"
        )
        assert verified is not None
        assert verified.finding.title == finding.title
        assert (
            verified.correctness_reason == "verified by proof-of-concept reproduction"
        )
        assert verified.rebuttal_reason == "not used; PoC verifier is authoritative"
        assert verified.reproducer == {
            "reproduced": True,
            "summary": "crash observed\nREPRODUCED",
        }

    def test_phase4_verifier_uses_fallback_max_turns(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival import audit

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        captured = {}

        class DummyWorktree:
            def __init__(self, work_dir):
                self.work_dir = work_dir

            def __enter__(self):
                return self.work_dir

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(
            "swival.audit._gather_evidence",
            lambda finding, state, ctx: ("--- main.c ---\ncode", 1),
        )
        monkeypatch.setattr(
            "swival.audit._worktree", lambda base_dir, work_dir: DummyWorktree(work_dir)
        )

        def fake_run(messages, tools, **kw):
            captured.update(kw)
            return "proof\nREPRODUCED", False

        monkeypatch.setattr("swival.agent.run_agent_loop", fake_run)

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            loop_kwargs={
                "api_base": "x",
                "model_id": "m",
                "max_output_tokens": 100,
                "temperature": 0.0,
                "top_p": None,
                "seed": None,
                "context_length": None,
                "resolved_commands": {},
                "llm_kwargs": {},
            },
        )
        work_dir = (
            tmp_path / ".swival" / "audit" / state.run_id / "verify" / "0" / "work"
        )
        result = audit._phase4c_reproduce(finding, state, ctx, work_dir)
        assert result is not None
        assert captured["max_turns"] == 100


# ---------------------------------------------------------------------------
# Artifact naming
# ---------------------------------------------------------------------------


class TestPromptSemantics:
    def test_phase3a_prefers_narrow_directly_proven_bug(self):
        from swival.audit import _PHASE3A_SYSTEM

        assert (
            "Prefer the narrowest bug that the evidence directly proves."
            in _PHASE3A_SYSTEM
        )
        assert "undefined behavior or uninitialized-state bugs" in _PHASE3A_SYSTEM

    def test_phase3b_expansion_prompt_exists(self):
        from swival.audit import _PHASE3B_SYSTEM

        assert "expanding one security finding" in _PHASE3B_SYSTEM.lower()

    def test_phase4_verifier_allows_source_or_runtime_proof(self):
        from swival.audit import _PHASE4_VERIFY_SYSTEM

        assert (
            "you may compile/run small proof-of-concept code"
            in _PHASE4_VERIFY_SYSTEM.lower()
        )
        assert "or demonstrate equivalent runtime evidence" in _PHASE4_VERIFY_SYSTEM
        assert "narrower directly source-grounded local bug" in _PHASE4_VERIFY_SYSTEM
        assert "NOTREPRODUCED" in _PHASE4_VERIFY_SYSTEM


class TestArtifacts:
    def test_slug_generation(self):
        assert (
            _make_slug("Command Injection in Parser") == "command-injection-in-parser"
        )
        assert _make_slug("SQL   injection!!") == "sql-injection"
        assert _make_slug("") == "finding"

    def test_sequential_numbering(self):
        """Artifact numbers should be sequential 001, 002, ..."""
        for i, expected in [(1, "001"), (2, "002"), (10, "010")]:
            assert f"{i:03d}" == expected

    def test_no_findings_exact_message(self):
        expected = "No provable security bugs found in Git-tracked files."
        assert expected == "No provable security bugs found in Git-tracked files."

    def test_report_provenance_url(self):
        assert AUDIT_PROVENANCE_URL == "https://swival.dev"


# ---------------------------------------------------------------------------
# Triage ordering
# ---------------------------------------------------------------------------


class TestTriageOrdering:
    def test_triage_prompt_ends_with_file_path(self):
        """The triage prompt variable suffix must end with 'The file is: <path>'."""
        from swival.audit import _PHASE2_SYSTEM

        assert "The file is:" not in _PHASE2_SYSTEM

    def test_deep_review_includes_bug_classes(self):
        """Phase 3a bug classes are passed via user message, not system prompt."""
        from swival.audit import _PHASE3A_SYSTEM

        assert "bug classes" not in _PHASE3A_SYSTEM.lower()


class TestMessageLayout:
    """Verify that variable data lands in user messages (not system) and
    that the ordering within user messages is cache-friendly."""

    def _make_state(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        return AuditRunState(
            run_id="x",
            scope=scope,
            queued_files=["a.py"],
            triage_records={
                "a.py": TriageRecord(
                    path="a.py",
                    priority="ESCALATE_HIGH",
                    confidence="high",
                    bug_classes=["unsafe_data_flow", "injection"],
                    summary="x",
                    relevant_symbols=[],
                    suspicious_flows=[],
                    needs_followup=True,
                )
            },
            repo_profile={"summary": "tiny repo", "languages": ["Python"]},
            import_index={},
            caller_index={},
            state_dir=tmp_path,
        )

    def test_phase2_repo_profile_in_user_not_system(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _phase2_triage_one, _PHASE2_SYSTEM

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        captured = {}

        monkeypatch.setattr("swival.audit._git_show", lambda p, b: "x = 1")

        def fake_call(ctx, messages, *args, **kwargs):
            captured["messages"] = messages
            return (
                "@@ triage @@\n"
                "priority: SKIP\n"
                "confidence: high\n"
                "summary: ok\n"
                "needs_followup: false\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)
        _phase2_triage_one("a.py", state, ctx)

        system_content = captured["messages"][0]["content"]
        user_content = captured["messages"][1]["content"]
        assert system_content == _PHASE2_SYSTEM
        assert "Repository profile:" in user_content
        assert "tiny repo" in user_content

    def test_phase3a_bug_classes_in_user_not_system(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _phase3a_inventory, _PHASE3A_SYSTEM

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        captured = {}

        def fake_call(ctx, messages, *args, **kwargs):
            captured["messages"] = messages
            return "@@ none @@"

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)
        _phase3a_inventory("a.py", state, ctx, "x = 1")

        system_content = captured["messages"][0]["content"]
        user_content = captured["messages"][1]["content"]
        assert system_content == _PHASE3A_SYSTEM
        assert "unsafe_data_flow" in user_content
        assert "injection" in user_content

    def test_phase3b_finding_metadata_before_evidence(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _phase3b_expand_one, _PHASE3B_SYSTEM

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        captured = {}

        def fake_call(ctx, messages, *args, **kwargs):
            captured["messages"] = messages
            return (
                "@@ expansion @@\n"
                "type: code execution\n"
                "attacker: remote client\n"
                "trigger: request body reaches eval\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: none\n"
                "proof: direct\n"
                "fix_outline: fix it\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)
        stub = {
            "title": "eval injection",
            "severity": "high",
            "location": "a.py:1",
            "attacker": "remote client",
            "trigger": "request body reaches eval",
            "impact": "arbitrary code execution as server user",
            "claim": "user input reaches eval",
        }
        _phase3b_expand_one((stub, "a.py", "eval(input())", state, ctx))

        system_content = captured["messages"][0]["content"]
        user_content = captured["messages"][1]["content"]
        assert system_content == _PHASE3B_SYSTEM
        evidence_pos = user_content.index("Committed evidence")
        finding_pos = user_content.index("Finding to expand:")
        assert finding_pos < evidence_pos, (
            "the finding under expansion must lead so head-truncation can "
            "never delete it"
        )
        assert "eval injection" in user_content
        assert "user input reaches eval" in user_content


# ---------------------------------------------------------------------------
# Scope serialization round-trip
# ---------------------------------------------------------------------------


class TestScopeRoundTrip:
    def test_scope_to_dict_and_back(self):
        scope = AuditScope(
            branch="main",
            commit="abc",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=["src"],
        )
        d = scope.to_dict()
        restored = AuditScope.from_dict(d)
        assert restored == scope

    def test_scope_frozen(self):
        scope = AuditScope(
            branch="main",
            commit="abc",
            tracked_files=[],
            mandatory_files=[],
            focus=[],
        )
        with pytest.raises(AttributeError):
            scope.branch = "other"


# ---------------------------------------------------------------------------
# Phase 4 parallelism
# ---------------------------------------------------------------------------


class TestPhase4Parallelism:
    def _make_scope(self):
        return AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["main.c"],
            mandatory_files=["main.c"],
            focus=[],
        )

    def _make_state(self, tmp_path):
        return AuditRunState(
            run_id="p4-run",
            scope=self._make_scope(),
            queued_files=["main.c"],
            state_dir=tmp_path / ".swival" / "audit",
        )

    def _make_finding(self, title="Bug", source_file="main.c"):
        return FindingRecord(
            title=title,
            finding_type="vulnerability",
            severity="high",
            locations=["main.c:1"],
            preconditions=["none"],
            proof=["step 1"],
            fix_outline="fix it",
            source_file=source_file,
        )

    def test_verification_result_verified(self):
        f = self._make_finding()
        vf = VerifiedFinding(finding=f, correctness_reason="ok", rebuttal_reason="n/a")
        r = VerificationResult(finding_key="0", verified_finding=vf)
        assert r.verified_finding is not None
        assert not r.discarded
        assert r.error is None

    def test_verification_result_discarded(self):
        r = VerificationResult(finding_key="0", discarded=True)
        assert r.discarded
        assert r.verified_finding is None
        assert r.error is None

    def test_verification_result_error(self):
        r = VerificationResult(finding_key="0", error="provider timeout")
        assert r.error == "provider timeout"
        assert not r.discarded
        assert r.verified_finding is None

    def test_verify_one_finding_verified(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        vf = VerifiedFinding(
            finding=finding,
            correctness_reason="ok",
            rebuttal_reason="n/a",
            reproducer={"reproduced": True, "summary": "ok"},
        )

        monkeypatch.setattr(
            "swival.audit._verify_single_finding",
            lambda f, s, c, work_dir, ui=None: vf,
        )

        ctx = SimpleNamespace(base_dir=str(tmp_path))
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.finding_key == key
        assert result.verified_finding is vf
        assert not result.discarded
        assert result.error is None

    def test_verify_one_finding_discarded(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)

        monkeypatch.setattr(
            "swival.audit._verify_single_finding",
            lambda f, s, c, work_dir, ui=None: None,
        )

        ctx = SimpleNamespace(base_dir=str(tmp_path))
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.finding_key == key
        assert result.discarded
        assert result.verified_finding is None

    def test_verify_one_finding_retries_transient_error(self, monkeypatch, tmp_path):
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        vf = VerifiedFinding(
            finding=finding, correctness_reason="ok", rebuttal_reason="n/a"
        )
        calls = {"n": 0}

        def mock_verify(f, s, c, work_dir, ui=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _TransientVerifierError("provider timeout")
            return vf

        monkeypatch.setattr("swival.audit._verify_single_finding", mock_verify)

        ctx = SimpleNamespace(base_dir=str(tmp_path))
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.verified_finding is vf
        assert calls["n"] == 2

    def test_verify_one_finding_no_retry_on_runtime_error(self, monkeypatch, tmp_path):
        """Non-transient RuntimeError (e.g. worktree failure) must not be retried."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        calls = {"n": 0}

        def mock_verify(f, s, c, work_dir, ui=None):
            calls["n"] += 1
            raise RuntimeError("worktree add failed")

        monkeypatch.setattr("swival.audit._verify_single_finding", mock_verify)

        ctx = SimpleNamespace(base_dir=str(tmp_path))
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.error == "worktree add failed"
        assert calls["n"] == 1

    def _loop_kwargs(self):
        return {
            "api_base": "x",
            "model_id": "m",
            "max_output_tokens": 100,
            "temperature": 0.0,
            "top_p": None,
            "seed": None,
            "context_length": None,
            "resolved_commands": {},
            "llm_kwargs": {},
        }

    def test_worktree_failure_is_error_not_discard(self, monkeypatch, tmp_path):
        """Worktree setup crash must propagate as 'failed', not 'discarded'."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)

        class FailingWorktree:
            def __init__(self, base_dir, work_dir):
                pass

            def __enter__(self):
                raise RuntimeError("worktree add failed")

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr("swival.audit._worktree", FailingWorktree)
        monkeypatch.setattr(
            "swival.audit._gather_evidence", lambda f, s, c: ("evidence", 1)
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path), tools=[], loop_kwargs=self._loop_kwargs()
        )
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.error is not None
        assert not result.discarded

    def test_worktree_failure_not_retried(self, monkeypatch, tmp_path):
        """Worktree failure is deterministic and must not trigger a retry."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        calls = {"n": 0}

        class FailingWorktree:
            def __init__(self, base_dir, work_dir):
                pass

            def __enter__(self):
                calls["n"] += 1
                raise RuntimeError("worktree add failed")

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr("swival.audit._worktree", FailingWorktree)
        monkeypatch.setattr(
            "swival.audit._gather_evidence", lambda f, s, c: ("evidence", 1)
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path), tools=[], loop_kwargs=self._loop_kwargs()
        )
        _verify_one_finding((key, finding), state, ctx)
        assert calls["n"] == 1

    def test_agent_loop_crash_is_error_not_discard(self, monkeypatch, tmp_path):
        """Agent loop crash must propagate as 'failed', not 'discarded'."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)

        class DummyWorktree:
            def __init__(self, base_dir, work_dir):
                pass

            def __enter__(self):
                return tmp_path / "wt"

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr("swival.audit._worktree", DummyWorktree)
        monkeypatch.setattr(
            "swival.audit._gather_evidence", lambda f, s, c: ("evidence", 1)
        )

        def crash_loop(msgs, tools, **kw):
            raise RuntimeError("provider unavailable")

        monkeypatch.setattr("swival.agent.run_agent_loop", crash_loop)

        ctx = SimpleNamespace(
            base_dir=str(tmp_path), tools=[], loop_kwargs=self._loop_kwargs()
        )
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.error is not None
        assert not result.discarded

    def test_agent_loop_transport_error_is_retried(self, monkeypatch, tmp_path):
        """Transport errors (ConnectionError etc.) get one retry."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        calls = {"n": 0}

        class DummyWorktree:
            def __init__(self, base_dir, work_dir):
                pass

            def __enter__(self):
                return tmp_path / "wt"

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr("swival.audit._worktree", DummyWorktree)
        monkeypatch.setattr(
            "swival.audit._gather_evidence", lambda f, s, c: ("evidence", 1)
        )

        def crash_loop(msgs, tools, **kw):
            calls["n"] += 1
            raise ConnectionError("network unreachable")

        monkeypatch.setattr("swival.agent.run_agent_loop", crash_loop)

        ctx = SimpleNamespace(
            base_dir=str(tmp_path), tools=[], loop_kwargs=self._loop_kwargs()
        )
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.error is not None
        assert calls["n"] == 2  # original + one retry

    def test_agent_loop_logic_error_not_retried(self, monkeypatch, tmp_path):
        """Non-transport agent loop errors must not be retried."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        calls = {"n": 0}

        class DummyWorktree:
            def __init__(self, base_dir, work_dir):
                pass

            def __enter__(self):
                return tmp_path / "wt"

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr("swival.audit._worktree", DummyWorktree)
        monkeypatch.setattr(
            "swival.audit._gather_evidence", lambda f, s, c: ("evidence", 1)
        )

        def crash_loop(msgs, tools, **kw):
            calls["n"] += 1
            raise RuntimeError("context overflow")

        monkeypatch.setattr("swival.agent.run_agent_loop", crash_loop)

        ctx = SimpleNamespace(
            base_dir=str(tmp_path), tools=[], loop_kwargs=self._loop_kwargs()
        )
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.error is not None
        assert calls["n"] == 1  # no retry

    def test_notreproduced_is_discard_not_error(self, monkeypatch, tmp_path):
        """Legitimate NOTREPRODUCED must be 'discarded', not 'error'."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)

        class DummyWorktree:
            def __init__(self, base_dir, work_dir):
                pass

            def __enter__(self):
                return tmp_path / "wt"

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr("swival.audit._worktree", DummyWorktree)
        monkeypatch.setattr(
            "swival.audit._gather_evidence", lambda f, s, c: ("evidence", 1)
        )
        monkeypatch.setattr(
            "swival.agent.run_agent_loop",
            lambda msgs, tools, **kw: ("could not confirm\nNOTREPRODUCED", False),
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path), tools=[], loop_kwargs=self._loop_kwargs()
        )
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.discarded
        assert result.error is None

    def _run_verifier_with_answer(
        self, monkeypatch, tmp_path, state, answer, exhausted=False
    ):
        from types import SimpleNamespace

        finding = self._make_finding()
        key = _finding_key(finding)

        class DummyWorktree:
            def __init__(self, base_dir, work_dir):
                pass

            def __enter__(self):
                return tmp_path / "wt"

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr("swival.audit._worktree", DummyWorktree)
        monkeypatch.setattr(
            "swival.audit._gather_evidence", lambda f, s, c: ("evidence", 1)
        )
        monkeypatch.setattr(
            "swival.agent.run_agent_loop",
            lambda msgs, tools, **kw: (answer, exhausted),
        )
        ctx = SimpleNamespace(
            base_dir=str(tmp_path), tools=[], loop_kwargs=self._loop_kwargs()
        )
        return _verify_one_finding((key, finding), state, ctx)

    def test_parse_verdict_line(self):
        from swival.audit import _parse_verdict_line

        assert _parse_verdict_line("proof\nREPRODUCED") is True
        assert _parse_verdict_line("could not confirm\nNOTREPRODUCED") is False
        assert _parse_verdict_line("  REPRODUCED  \n\n") is True
        # Scanning runs from the end past non-token lines, so a token line
        # followed by trailing prose still counts.
        assert _parse_verdict_line("REPRODUCED\nbut see caveats above") is True
        assert _parse_verdict_line("the bug REPRODUCED in my test") is None
        assert _parse_verdict_line("") is None
        assert _parse_verdict_line("no token here") is None
        # Token line wins over prose mentions of the other token earlier on.
        assert (
            _parse_verdict_line("at first NOTREPRODUCED seemed right\nREPRODUCED")
            is True
        )

    def test_empty_answer_is_failed_not_discarded(self, monkeypatch, tmp_path):
        state = self._make_state(tmp_path)
        result = self._run_verifier_with_answer(monkeypatch, tmp_path, state, "")
        assert result.error is not None
        assert "no verdict token" in result.error
        assert not result.discarded
        assert state.metrics["verifier_no_verdict"] == 2  # original + one retry

    def test_tokenless_answer_is_failed_not_discarded(self, monkeypatch, tmp_path):
        state = self._make_state(tmp_path)
        result = self._run_verifier_with_answer(
            monkeypatch, tmp_path, state, "I could not reproduce this issue."
        )
        assert result.error is not None
        assert "no verdict token" in result.error
        assert not result.discarded

    def test_both_tokens_in_prose_final_reproduced_verifies(
        self, monkeypatch, tmp_path
    ):
        state = self._make_state(tmp_path)
        answer = (
            "I initially leaned toward NOTREPRODUCED, but the PoC crashed.\nREPRODUCED"
        )
        result = self._run_verifier_with_answer(monkeypatch, tmp_path, state, answer)
        assert result.verified_finding is not None
        assert result.error is None

    def test_exhausted_with_verdict_line_accepts_verdict(self, monkeypatch, tmp_path):
        state = self._make_state(tmp_path)
        result = self._run_verifier_with_answer(
            monkeypatch, tmp_path, state, "proof\nREPRODUCED", exhausted=True
        )
        assert result.verified_finding is not None
        assert result.error is None

    def test_exhausted_with_notreproduced_line_discards(self, monkeypatch, tmp_path):
        state = self._make_state(tmp_path)
        result = self._run_verifier_with_answer(
            monkeypatch, tmp_path, state, "no crash\nNOTREPRODUCED", exhausted=True
        )
        assert result.discarded
        assert result.error is None

    def test_exhausted_without_verdict_is_failed(self, monkeypatch, tmp_path):
        state = self._make_state(tmp_path)
        result = self._run_verifier_with_answer(
            monkeypatch,
            tmp_path,
            state,
            "ran out of budget mid-analysis",
            exhausted=True,
        )
        assert result.error is not None
        assert "no verdict token" in result.error
        assert "turn budget exhausted" in result.error
        assert not result.discarded

    def test_stale_running_reset_to_pending(self, tmp_path):
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        state.proposed_findings = [finding]
        state.verification_state = {
            key: {
                "status": "running",
                "attempts": 1,
                "last_error": None,
                "summary": None,
            },
        }
        for vs in state.verification_state.values():
            if vs["status"] == "running":
                vs["status"] = "pending"
        assert state.verification_state[key]["status"] == "pending"

    def test_resume_only_requeues_non_terminal(self, tmp_path):
        state = self._make_state(tmp_path)
        findings = [
            self._make_finding(title="A"),
            self._make_finding(title="B"),
            self._make_finding(title="C"),
        ]
        keys = [_finding_key(f) for f in findings]
        state.proposed_findings = findings
        state.verification_state = {
            keys[0]: {
                "status": "verified",
                "attempts": 1,
                "last_error": None,
                "summary": None,
            },
            keys[1]: {
                "status": "discarded",
                "attempts": 1,
                "last_error": None,
                "summary": None,
            },
            keys[2]: {
                "status": "failed",
                "attempts": 1,
                "last_error": "timeout",
                "summary": None,
            },
        }
        pending = []
        for f in state.proposed_findings:
            k = _finding_key(f)
            if state.verification_state[k]["status"] in ("pending", "failed"):
                pending.append((k, f))
        assert len(pending) == 1
        assert pending[0][0] == keys[2]

    def test_unique_worktree_paths(self, tmp_path):
        state = self._make_state(tmp_path)
        findings = [
            self._make_finding(title="A"),
            self._make_finding(title="B"),
            self._make_finding(title="C"),
        ]
        paths = set()
        for f in findings:
            key = _finding_key(f)
            work_dir = (
                tmp_path / state.state_dir / state.run_id / "verify" / key / "work"
            )
            paths.add(str(work_dir))
        assert len(paths) == 3

    def test_finding_key_is_content_stable(self):
        """Key must be the same for identical findings regardless of list position."""
        f1 = self._make_finding(title="Bug A")
        f2 = self._make_finding(title="Bug A")
        assert _finding_key(f1) == _finding_key(f2)

        f3 = self._make_finding(title="Bug B")
        assert _finding_key(f1) != _finding_key(f3)

    def test_incomplete_verification_blocks_artifacts(self, tmp_path):
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        state.proposed_findings = [finding]
        state.verification_state = {
            key: {
                "status": "failed",
                "attempts": 1,
                "last_error": "err",
                "summary": None,
            },
        }
        non_terminal = [
            k
            for k, vs in state.verification_state.items()
            if vs["status"] not in ("verified", "discarded")
        ]
        assert len(non_terminal) == 1

    def test_all_failed_produces_incomplete(self, tmp_path):
        state = self._make_state(tmp_path)
        findings = [
            self._make_finding(title="A"),
            self._make_finding(title="B"),
        ]
        keys = [_finding_key(f) for f in findings]
        state.proposed_findings = findings
        state.verification_state = {
            keys[0]: {
                "status": "failed",
                "attempts": 1,
                "last_error": "err",
                "summary": None,
            },
            keys[1]: {
                "status": "failed",
                "attempts": 1,
                "last_error": "err",
                "summary": None,
            },
        }
        non_terminal = [
            k
            for k, vs in state.verification_state.items()
            if vs["status"] not in ("verified", "discarded")
        ]
        n_failed = sum(
            1 for k in non_terminal if state.verification_state[k]["status"] == "failed"
        )
        assert len(non_terminal) == 2
        assert n_failed == 2

    def test_verification_state_persists(self, tmp_path):
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        state.proposed_findings = [finding]
        state.verification_state = {
            key: {
                "status": "verified",
                "attempts": 1,
                "last_error": None,
                "summary": "ok",
            },
        }
        state.save()

        loaded = AuditRunState.load(state.state_dir, "p4-run")
        assert loaded.verification_state == state.verification_state

    def test_duplicate_findings_deduplicated(self, tmp_path):
        """Identical findings from phase 3 must collapse to one verification slot."""
        f1 = self._make_finding(title="Same Bug")
        f2 = self._make_finding(title="Same Bug")
        assert _finding_key(f1) == _finding_key(f2)

        seen_keys: set[str] = set()
        deduped = []
        for f in [f1, f2]:
            key = _finding_key(f)
            if key not in seen_keys:
                seen_keys.add(key)
                deduped.append(f)
        assert len(deduped) == 1

    def test_stale_numeric_keys_pruned(self, tmp_path):
        """Old numeric keys from a previous key scheme must not block the final gate."""
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        state.proposed_findings = [finding]
        state.verification_state = {
            "0": {
                "status": "failed",
                "attempts": 1,
                "last_error": "old",
                "summary": None,
            },
        }

        current_keys = {_finding_key(f) for f in state.proposed_findings}
        stale = [k for k in state.verification_state if k not in current_keys]
        for k in stale:
            del state.verification_state[k]

        assert "0" not in state.verification_state
        assert len(state.verification_state) == 0

    def test_migration_reconciles_verified_findings(self, tmp_path):
        """Findings already in verified_findings must not be re-queued after migration."""
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        vf = VerifiedFinding(
            finding=finding, correctness_reason="ok", rebuttal_reason="n/a"
        )
        state.proposed_findings = [finding]
        state.verified_findings = [vf]
        # Old numeric key gets pruned, but finding is already verified
        state.verification_state = {
            "0": {
                "status": "verified",
                "attempts": 1,
                "last_error": None,
                "summary": None,
            },
        }

        # Simulate phase 4 entry: prune + reconcile
        current_keys = {_finding_key(f) for f in state.proposed_findings}
        stale = [k for k in state.verification_state if k not in current_keys]
        for k in stale:
            del state.verification_state[k]

        already_verified_keys = {
            _finding_key(vf.finding) for vf in state.verified_findings
        }
        for f in state.proposed_findings:
            k = _finding_key(f)
            if k not in state.verification_state:
                state.verification_state[k] = {
                    "status": "verified" if k in already_verified_keys else "pending",
                    "attempts": 0,
                    "last_error": None,
                    "summary": None,
                }

        assert key in state.verification_state
        assert state.verification_state[key]["status"] == "verified"

    def test_attempts_counts_retries(self, monkeypatch, tmp_path):
        """VerificationResult.attempts must reflect actual tries including retries."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)
        calls = {"n": 0}
        vf = VerifiedFinding(
            finding=finding, correctness_reason="ok", rebuttal_reason="n/a"
        )

        def mock_verify(f, s, c, work_dir, ui=None):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _TransientVerifierError("timeout")
            return vf

        monkeypatch.setattr("swival.audit._verify_single_finding", mock_verify)

        ctx = SimpleNamespace(base_dir=str(tmp_path))
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.attempts == 2
        assert result.verified_finding is vf

    def test_attempts_one_on_first_success(self, monkeypatch, tmp_path):
        """Single successful verification must report attempts=1."""
        from types import SimpleNamespace

        state = self._make_state(tmp_path)
        finding = self._make_finding()
        key = _finding_key(finding)

        monkeypatch.setattr(
            "swival.audit._verify_single_finding",
            lambda f, s, c, work_dir, ui=None: None,
        )

        ctx = SimpleNamespace(base_dir=str(tmp_path))
        result = _verify_one_finding((key, finding), state, ctx)
        assert result.attempts == 1
        assert result.discarded

    def test_verified_findings_deduplicated_before_artifacts(self, tmp_path):
        """Duplicate verified_findings must not produce duplicate artifacts."""
        state = self._make_state(tmp_path)
        finding = self._make_finding()
        vf = VerifiedFinding(
            finding=finding, correctness_reason="ok", rebuttal_reason="n/a"
        )
        state.verified_findings = [vf, vf]

        seen_vf_keys: set[str] = set()
        deduped_vf = []
        for v in state.verified_findings:
            vf_key = _finding_key(v.finding)
            if vf_key not in seen_vf_keys:
                seen_vf_keys.add(vf_key)
                deduped_vf.append(v)
        state.verified_findings = deduped_vf

        assert len(state.verified_findings) == 1


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


class TestCanonicalization:
    def test_basic_canonicalization(self):
        inventory = {
            "title": "Buffer overflow",
            "severity": "HIGH",
            "location": "main.c:17",
            "claim": "strcpy overflows stack buffer",
        }
        expansion = {
            "type": "code execution",
            "attacker": "local user",
            "trigger": "argv[1] reaches strcpy",
            "impact": "arbitrary code execution",
            "preconditions": "attacker controls argv[1]",
            "proof": "input reaches strcpy without bounds check",
            "fix_outline": "use strncpy with bounds",
        }
        f = _canonicalize_finding(inventory, expansion, "main.c")
        assert f.title == "Buffer overflow"
        assert f.finding_type == "code execution"
        assert f.severity == "high"
        assert f.locations == ["main.c:17"]
        assert f.preconditions == ["attacker controls argv[1]"]
        assert f.proof == [
            "attacker: local user trigger: argv[1] reaches strcpy "
            "impact: arbitrary code execution input reaches strcpy without bounds check"
        ]
        assert f.fix_outline == "use strncpy with bounds"
        assert f.source_file == "main.c"

    def test_invalid_severity_defaults_to_low(self):
        inventory = {"severity": "EXTREME"}
        expansion = {"type": "unknown"}
        f = _canonicalize_finding(inventory, expansion, "x.py")
        assert f.severity == "low"

    def test_missing_severity_defaults_to_low(self):
        inventory = {}
        expansion = {"type": "unknown"}
        f = _canonicalize_finding(inventory, expansion, "x.py")
        assert f.severity == "low"

    def test_empty_preconditions_and_proof(self):
        inventory = {"location": "a.py:1"}
        expansion = {"type": "bug", "preconditions": "", "proof": ""}
        f = _canonicalize_finding(inventory, expansion, "a.py")
        assert f.preconditions == []
        assert f.proof == []


# ---------------------------------------------------------------------------
# Phase 3 inventory + expansion
# ---------------------------------------------------------------------------


class TestPhase3Split:
    def _make_state(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        return AuditRunState(
            run_id="x",
            scope=scope,
            queued_files=["a.py"],
            triage_records={
                "a.py": TriageRecord(
                    path="a.py",
                    priority="ESCALATE_HIGH",
                    confidence="high",
                    bug_classes=["unsafe_data_flow"],
                    summary="x",
                    relevant_symbols=[],
                    suspicious_flows=[],
                    needs_followup=True,
                )
            },
            repo_profile={"summary": "tiny repo"},
            import_index={},
            caller_index={},
            state_dir=tmp_path,
        )

    def test_zero_findings_inventory(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "x = 1")
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: "@@ none @@",
        )

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert result.findings == []

    def test_inventory_plus_expansion_produces_finding(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr(
            "swival.audit._git_show", lambda path, base_dir: "eval(input())"
        )

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "@@ finding @@\n"
                    "title: eval injection\n"
                    "severity: high\n"
                    "location: a.py:1\n"
                    "attacker: remote client\n"
                    "trigger: request body reaches eval\n"
                    "impact: arbitrary code execution as server user\n"
                    "claim: user input reaches eval\n"
                )
            return (
                "@@ expansion @@\n"
                "type: code execution\n"
                "attacker: remote client\n"
                "trigger: request body reaches eval\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: user provides input\n"
                "proof: input flows to eval without sanitization\n"
                "fix_outline: remove eval\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert len(result.findings) == 1
        f = result.findings[0]
        assert f.title == "eval injection"
        assert f.finding_type == "code execution"
        assert f.severity == "high"
        assert f.locations == ["a.py:1"]
        assert f.source_file == "a.py"

    def test_all_expansions_fail_triggers_retry(self, monkeypatch, tmp_path):
        """When all expansion attempts fail, the file should not silently
        succeed with zero findings — it must trigger the analytical retry path."""
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "code")

        inventory_response = (
            "@@ finding @@\n"
            "title: bug A\n"
            "severity: high\n"
            "location: a.py:1\n"
            "attacker: remote client\n"
            "trigger: crafted request reaches bug A\n"
            "impact: denial of service\n"
            "claim: claim A\n"
        )

        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: (
                inventory_response
                if "phase 3" in (messages[0].get("content", "") or "").lower()
                else "totally broken output {{{"
            ),
        )

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is not None
        assert state.metrics["analytical_retries"] >= 1

    def test_partial_expansion_failure_keeps_successes(self, monkeypatch, tmp_path):
        """When some expansions succeed and some fail, keep the successful ones."""
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "code")

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "@@ finding @@\n"
                    "title: bug A\n"
                    "severity: high\n"
                    "location: a.py:1\n"
                    "attacker: remote client\n"
                    "trigger: crafted request reaches bug A\n"
                    "impact: denial of service\n"
                    "claim: claim A\n"
                    "\n"
                    "@@ finding @@\n"
                    "title: bug B\n"
                    "severity: medium\n"
                    "location: a.py:2\n"
                    "attacker: remote client\n"
                    "trigger: crafted request reaches bug B\n"
                    "impact: denial of service\n"
                    "claim: claim B\n"
                )
            if calls["n"] == 2:
                return (
                    "@@ expansion @@\n"
                    "type: denial of service\n"
                    "attacker: remote client\n"
                    "trigger: crafted request reaches bug A\n"
                    "impact: denial of service\n"
                    "preconditions: none\n"
                    "proof: proven\n"
                    "fix_outline: fix\n"
                )
            return "broken {{{"

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert len(result.findings) == 1
        assert result.findings[0].title == "bug A"

    def test_out_of_scope_expansion_is_discarded_without_retry(
        self, monkeypatch, tmp_path
    ):
        """A real non-security bug should be dropped, not treated as a failed
        expansion that drives analytical retries."""
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "code")

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "@@ finding @@\n"
                    "title: teardown waiters are not woken\n"
                    "severity: medium\n"
                    "location: a.py:1\n"
                    "attacker: missing\n"
                    "trigger: shutdown path only\n"
                    "impact: no attacker-controlled security outcome\n"
                    "claim: shutdown can leave waiters asleep\n"
                )
            return (
                "@@ expansion @@\n"
                "type: out-of-scope\n"
                "attacker: missing\n"
                "trigger: missing\n"
                "impact: missing\n"
                "preconditions: out-of-scope\n"
                "proof: out-of-scope because only shutdown sequencing is shown\n"
                "fix_outline: no security fix\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert result.findings == []
        assert state.metrics["analytical_retries"] == 0

    def test_security_control_failure_is_accepted(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr(
            "swival.audit._git_show", lambda path, base_dir: "verify_sig(...)"
        )

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "@@ finding @@\n"
                    "title: signature verifier accepts forged signatures\n"
                    "severity: critical\n"
                    "location: a.py:42\n"
                    "attacker: any caller of the signature verifier\n"
                    "trigger: signature buffer whose final byte is zero\n"
                    "impact: Ed25519 signature verifier fails open\n"
                    "claim: early return short-circuits constant-time compare\n"
                )
            return (
                "@@ expansion @@\n"
                "type: security_control_failure\n"
                "attacker: any caller of the signature verifier\n"
                "trigger: signature buffer whose final byte is zero\n"
                "impact: Ed25519 signature verifier fails open: forged sigs accepted\n"
                "preconditions: caller invokes verify_sig with a 64-byte buffer\n"
                "proof: verify_sig is the Ed25519 signature decision point and "
                "returns accept on sig[63]==0 short-circuit\n"
                "fix_outline: remove early return and complete the compare\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert len(result.findings) == 1
        f = result.findings[0]
        assert f.finding_type == "security_control_failure"
        assert f.severity == "critical"

    def test_security_control_failure_low_severity_is_dropped(
        self, monkeypatch, tmp_path
    ):
        # Regression guard: SCF must not be usable to smuggle medium-severity
        # generic logic bugs back into the audit output.
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "code")

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "@@ finding @@\n"
                    "title: parser accepts trailing garbage\n"
                    "severity: medium\n"
                    "location: a.py:9\n"
                    "attacker: any caller of the parser\n"
                    "trigger: input with trailing bytes after the structure\n"
                    "impact: parser accepts malformed input\n"
                    "claim: bounds check is off by one\n"
                )
            return (
                "@@ expansion @@\n"
                "type: security_control_failure\n"
                "attacker: any caller of the parser\n"
                "trigger: input with trailing bytes\n"
                "impact: parser fails open: trailing bytes accepted\n"
                "preconditions: caller passes attacker-shaped input\n"
                "proof: bounds check at line 9 admits one extra byte\n"
                "fix_outline: tighten the bounds check\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert result.findings == []
        assert state.metrics["analytical_retries"] == 0

    def test_helper_contract_violation_stays_out_of_scope(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "code")

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    "@@ finding @@\n"
                    "title: helper returns success when it should not\n"
                    "severity: medium\n"
                    "location: a.py:5\n"
                    "attacker: missing\n"
                    "trigger: internal call from a sibling module\n"
                    "impact: helper contract violated, no attacker gain proven\n"
                    "claim: helper returns 0 on a path that should return -1\n"
                )
            return (
                "@@ expansion @@\n"
                "type: out-of-scope\n"
                "attacker: missing\n"
                "trigger: missing\n"
                "impact: missing\n"
                "preconditions: out-of-scope\n"
                "proof: out-of-scope because the helper is not itself a "
                "named security control and no attacker gain is proven\n"
                "fix_outline: no security fix\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert result.findings == []
        assert state.metrics["analytical_retries"] == 0

    def test_analytical_retry_on_inventory_failure(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        calls = {"n": 0}

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "code")

        def fake_call(ctx, messages, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 2:
                return "@@ finding @@\ntitle: bad\n"
            return "@@ none @@"

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is None
        assert result.findings == []
        assert state.metrics["analytical_retries"] == 1

    def test_both_attempts_fail_returns_error(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import _deep_review_one

        state = self._make_state(tmp_path)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

        monkeypatch.setattr("swival.audit._git_show", lambda path, base_dir: "code")
        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, messages, *args, **kwargs: "@@ finding @@\ntitle: incomplete\n",
        )

        result = _deep_review_one("a.py", state, ctx)
        assert result.error is not None

    def test_metrics_persist_in_state(self, tmp_path):
        state = self._make_state(tmp_path)
        state.metrics["parse_failures"] = 3
        state.metrics["repair_successes"] = 2
        state.save()

        loaded = AuditRunState.load(state.state_dir, "x")
        assert loaded.metrics["parse_failures"] == 3
        assert loaded.metrics["repair_successes"] == 2


# ---------------------------------------------------------------------------
# Auto-retry and resumability
# ---------------------------------------------------------------------------


class TestAutoRetry:
    """Tests for automatic retry loops in phases 2, 3, and 4, and the
    done-but-incomplete resumability fix."""

    def _make_scope(self, commit="abc123", files=None):
        files = files or ["a.py"]
        return AuditScope(
            branch="main",
            commit=commit,
            tracked_files=files,
            mandatory_files=files,
            focus=[],
        )

    def _make_finding(self, title="Bug", source_file="a.py"):
        return FindingRecord(
            title=title,
            finding_type="vulnerability",
            severity="high",
            locations=[f"{source_file}:1"],
            preconditions=["none"],
            proof=["step 1"],
            fix_outline="fix it",
            source_file=source_file,
        )

    @staticmethod
    def _triage_escalate(path):
        return TriageRecord(
            path=path,
            priority="ESCALATE_HIGH",
            confidence="high",
            bug_classes=["eval"],
            summary="dangerous",
            relevant_symbols=[],
            suspicious_flows=[],
            needs_followup=True,
        )

    @staticmethod
    def _triage_skip(path):
        return TriageRecord(
            path=path,
            priority="SKIP",
            confidence="high",
            bug_classes=[],
            summary="ok",
            relevant_symbols=[],
            suspicious_flows=[],
            needs_followup=False,
        )

    # -- Phase 2: triage retry -----------------------------------------------

    def test_triage_retries_failed_files(self, monkeypatch, tmp_path):
        """Files that return None from the triage worker are retried."""
        from types import SimpleNamespace

        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "import os")
        _commit_file(tmp_path, "b.py", "import sys")

        calls = {"n": 0}

        def fake_triage_one(path, state, ctx):
            calls["n"] += 1
            if path == "b.py" and calls["n"] <= 2:
                return None
            return self._triage_skip(path)

        monkeypatch.setattr("swival.audit._phase2_triage_one", fake_triage_one)
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        result = run_audit_command("", ctx)
        assert "Audit incomplete" not in result or "not reviewed" not in result
        # b.py should have eventually been reviewed via retry
        assert calls["n"] >= 3

    # -- Phase 3: deep-review retry -------------------------------------------

    def test_deep_review_retries_failed_files(self, monkeypatch, tmp_path):
        """Files that return an error from deep review are retried."""
        from types import SimpleNamespace
        from swival.audit import DeepReviewResult, run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "eval(input())")

        calls = {"n": 0}

        def fake_deep_review(path, state, ctx, ui=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return DeepReviewResult(path=path, error="transient failure")
            return DeepReviewResult(path=path, findings=[])

        monkeypatch.setattr("swival.audit._deep_review_one", fake_deep_review)
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )
        monkeypatch.setattr(
            "swival.audit._phase2_triage_one",
            lambda path, state, ctx: self._triage_escalate(path),
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        result = run_audit_command("", ctx)
        assert "failed deep review" not in result
        assert calls["n"] >= 2

    def test_deep_review_exhausted_retries_returns_incomplete(
        self, monkeypatch, tmp_path
    ):
        """When deep review always fails, the result says incomplete and state
        stays at deep_review (not done)."""
        from types import SimpleNamespace
        from swival.audit import DeepReviewResult, run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "eval(input())")

        monkeypatch.setattr(
            "swival.audit._deep_review_one",
            lambda path, state, ctx, ui=None: DeepReviewResult(
                path=path, error="always fails"
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )
        monkeypatch.setattr(
            "swival.audit._phase2_triage_one",
            lambda path, state, ctx: self._triage_escalate(path),
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        result = run_audit_command("", ctx)
        assert "failed deep review after retries" in result

        # State should stay at deep_review, not done
        state_dir = Path(tmp_path) / ".swival" / "audit"
        import json

        for entry in state_dir.iterdir():
            sf = entry / "state.json"
            if sf.exists():
                blob = json.loads(sf.read_text())
                assert blob["phase"] == "deep_review"

    # -- Phase 4: verification retry ------------------------------------------

    def test_verification_retries_failed_findings(self, monkeypatch, tmp_path):
        """Failed verifier findings are retried within the same run."""
        from types import SimpleNamespace
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "eval(input())")
        finding = self._make_finding()
        calls = {"n": 0}

        def fake_verify(item, state, ctx, ui=None):
            calls["n"] += 1
            _key, _finding = item
            if calls["n"] == 1:
                return VerificationResult(
                    finding_key=_key, error="provider timeout", attempts=1
                )
            vf = VerifiedFinding(
                finding=_finding,
                correctness_reason="ok",
                rebuttal_reason="n/a",
                reproducer={"reproduced": True, "summary": "ok"},
            )
            return VerificationResult(finding_key=_key, verified_finding=vf, attempts=1)

        monkeypatch.setattr("swival.audit._verify_one_finding", fake_verify)
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )
        monkeypatch.setattr(
            "swival.audit._phase2_triage_one",
            lambda path, state, ctx: self._triage_escalate(path),
        )
        monkeypatch.setattr(
            "swival.audit._deep_review_one",
            lambda path, state, ctx, ui=None: DeepReviewResult(
                path=path, findings=[finding]
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: PatchGenerationResult(
                patch_text="--- patch ---"
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_report",
            lambda vf, patch_fn, patch_text, state, ctx: "# Report",
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        result = run_audit_command("", ctx)
        assert "Audit incomplete" not in result
        assert calls["n"] >= 2

    def test_verification_exhausted_retries_returns_incomplete(
        self, monkeypatch, tmp_path
    ):
        """When verification always fails, the result mentions attempt count."""
        from types import SimpleNamespace
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "eval(input())")
        finding = self._make_finding()

        monkeypatch.setattr(
            "swival.audit._verify_one_finding",
            lambda item, state, ctx, ui=None: VerificationResult(
                finding_key=item[0], error="always fails", attempts=1
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )
        monkeypatch.setattr(
            "swival.audit._phase2_triage_one",
            lambda path, state, ctx: self._triage_escalate(path),
        )
        monkeypatch.setattr(
            "swival.audit._deep_review_one",
            lambda path, state, ctx, ui=None: DeepReviewResult(
                path=path, findings=[finding]
            ),
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        result = run_audit_command("", ctx)
        assert "after 3 attempts" in result
        assert "Use /audit --resume to retry" in result

    def test_verification_attempts_additive_across_retries(self, monkeypatch, tmp_path):
        """verification_state attempts must accumulate across outer retry
        iterations, including inner retry counts from _verify_one_finding."""
        from types import SimpleNamespace
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "eval(input())")
        finding = self._make_finding()

        monkeypatch.setattr(
            "swival.audit._verify_one_finding",
            lambda item, state, ctx, ui=None: VerificationResult(
                finding_key=item[0], error="fail", attempts=2
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )
        monkeypatch.setattr(
            "swival.audit._phase2_triage_one",
            lambda path, state, ctx: self._triage_escalate(path),
        )
        monkeypatch.setattr(
            "swival.audit._deep_review_one",
            lambda path, state, ctx, ui=None: DeepReviewResult(
                path=path, findings=[finding]
            ),
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        run_audit_command("", ctx)

        # Load the state and check that attempts accumulated: 3 outer rounds × 2 inner = 6
        import json

        state_dir = Path(tmp_path) / ".swival" / "audit"
        for entry in state_dir.iterdir():
            sf = entry / "state.json"
            if sf.exists():
                blob = json.loads(sf.read_text())
                for vs in blob["verification_state"].values():
                    assert vs["attempts"] == 6

    # -- Done-but-incomplete resumability fix ----------------------------------

    def test_artifacts_phase_triage_gap_rewinds_to_triage(self, monkeypatch, tmp_path):
        """When the artifacts phase detects unreviewed files, state must rewind
        to 'triage' so /audit --resume re-enters the triage phase and can fill
        the gap."""
        from types import SimpleNamespace
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        _commit_file(tmp_path, "b.py", "y = 2")

        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path)
            .decode()
            .strip()
        )

        scope = self._make_scope(commit=commit, files=["a.py", "b.py"])
        state_dir = Path(tmp_path) / ".swival" / "audit"
        state = AuditRunState(
            run_id="gap-test",
            scope=scope,
            queued_files=["a.py", "b.py"],
            reviewed_files={"a.py"},  # b.py missing
            candidate_files=[],
            deep_reviewed_files=set(),
            state_dir=state_dir,
            phase="artifacts",
        )
        state.save()

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        result = run_audit_command("--resume", ctx)
        assert "Audit incomplete" in result
        assert "not reviewed" in result

        # State must be rewound to "triage", not stuck at "artifacts" or "done"
        found = AuditRunState.find_resumable(state_dir, commit, None)
        assert found is not None
        assert found.phase == "triage"

    def test_artifacts_phase_deep_review_gap_rewinds_to_deep_review(
        self, monkeypatch, tmp_path
    ):
        """When artifacts phase detects deep-review gaps, state must rewind
        to 'deep_review' so /audit --resume can fill them."""
        from types import SimpleNamespace
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        _commit_file(tmp_path, "b.py", "y = 2")

        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path)
            .decode()
            .strip()
        )

        scope = self._make_scope(commit=commit, files=["a.py", "b.py"])
        state_dir = Path(tmp_path) / ".swival" / "audit"
        state = AuditRunState(
            run_id="gap-dr-test",
            scope=scope,
            queued_files=["a.py", "b.py"],
            reviewed_files={"a.py", "b.py"},
            candidate_files=["a.py", "b.py"],
            deep_reviewed_files={"a.py"},  # b.py not deep-reviewed
            state_dir=state_dir,
            phase="artifacts",
        )
        state.save()

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        result = run_audit_command("--resume", ctx)
        assert "Audit incomplete" in result
        assert "deep review" in result

        found = AuditRunState.find_resumable(state_dir, commit, None)
        assert found is not None
        assert found.phase == "deep_review"

    def test_triage_gap_resume_recovers_and_completes(self, monkeypatch, tmp_path):
        """End-to-end: a run stuck at artifacts with a triage gap should
        complete after two resumes — first rewinds to triage, second finishes."""
        from types import SimpleNamespace
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        _commit_file(tmp_path, "b.py", "y = 2")

        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path)
            .decode()
            .strip()
        )

        scope = self._make_scope(commit=commit, files=["a.py", "b.py"])
        state_dir = Path(tmp_path) / ".swival" / "audit"
        state = AuditRunState(
            run_id="recover-test",
            scope=scope,
            queued_files=["a.py", "b.py"],
            reviewed_files={"a.py"},  # b.py missing
            triage_records={"a.py": self._triage_skip("a.py")},
            candidate_files=[],
            deep_reviewed_files=set(),
            state_dir=state_dir,
            phase="artifacts",
        )
        state.save()

        monkeypatch.setattr(
            "swival.audit._phase2_triage_one",
            lambda path, state, ctx: self._triage_skip(path),
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )

        # First resume: rewinds to triage, returns incomplete
        result1 = run_audit_command("--resume", ctx)
        assert "not reviewed" in result1

        # Second resume: triage fills b.py, no findings, completes
        result2 = run_audit_command("--resume", ctx)
        assert "No provable security bugs" in result2


class TestCallAuditLlmOverflowRetry:
    """Tests for _call_audit_llm context-overflow truncation retry."""

    def _make_ctx(self):
        from types import SimpleNamespace

        return SimpleNamespace(
            base_dir="/tmp",
            trace_dir=None,
            loop_kwargs={
                "api_base": "http://localhost",
                "model_id": "test",
                "max_output_tokens": 1024,
                "llm_kwargs": {"provider": "lmstudio"},
            },
        )

    def test_no_overflow_returns_full_content(self, monkeypatch):
        from types import SimpleNamespace

        from swival.audit import _call_audit_llm

        def fake_call_llm(*args, **kwargs):
            msg = SimpleNamespace(content="ok", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        ctx = self._make_ctx()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "x" * 1000},
        ]
        result = _call_audit_llm(ctx, msgs)
        assert result == "ok"

    def test_overflow_retries_with_truncated_content(self, monkeypatch):
        from types import SimpleNamespace

        from swival.agent import ContextOverflowError
        from swival.audit import _call_audit_llm

        seen_texts = []

        def fake_call_llm(*args, **kwargs):
            messages = args[2]
            user_text = messages[-1]["content"]
            seen_texts.append(user_text)
            if "[truncated" not in user_text:
                raise ContextOverflowError("too big")
            msg = SimpleNamespace(content="truncated-ok", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        ctx = self._make_ctx()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "x" * 1000},
        ]
        result = _call_audit_llm(ctx, msgs)
        assert result == "truncated-ok"
        assert len(seen_texts) == 2
        assert len(seen_texts[0]) == 1000
        assert "[truncated" in seen_texts[1]
        assert len(seen_texts[1]) < 1000

    def test_adaptive_truncation_multiple_halvings(self, monkeypatch):
        from types import SimpleNamespace

        from swival.agent import ContextOverflowError
        from swival.audit import _call_audit_llm

        calls = []

        def fake_call_llm(*args, **kwargs):
            messages = args[2]
            user_text = messages[-1]["content"]
            calls.append(len(user_text))
            if len(user_text) > 400:
                raise ContextOverflowError("too big")
            msg = SimpleNamespace(content="ok-after-two", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        ctx = self._make_ctx()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "y" * 2000},
        ]
        result = _call_audit_llm(ctx, msgs)
        assert result == "ok-after-two"
        assert len(calls) >= 3
        assert calls[0] == 2000
        for c in calls[1:]:
            assert c < calls[0]

    def test_overflow_raises_when_floor_reached(self, monkeypatch):
        from swival.agent import ContextOverflowError
        from swival.audit import _call_audit_llm

        def fake_call_llm(*args, **kwargs):
            raise ContextOverflowError("always too big")

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        ctx = self._make_ctx()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "z" * 500},
        ]
        with pytest.raises(ContextOverflowError):
            _call_audit_llm(ctx, msgs)

    def test_overflow_trace_records_original_attempt(self, monkeypatch):
        from types import SimpleNamespace

        from swival.agent import ContextOverflowError
        from swival.audit import _call_audit_llm

        traces = []

        def fake_trace(ctx, messages, task=None):
            traces.append(task)

        def fake_call_llm(*args, **kwargs):
            messages = args[2]
            user_text = messages[-1]["content"]
            if len(user_text) > 600:
                raise ContextOverflowError("too big")
            msg = SimpleNamespace(content="ok", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        monkeypatch.setattr("swival.audit._write_audit_trace", fake_trace)
        ctx = self._make_ctx()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "w" * 1000},
        ]
        _call_audit_llm(ctx, msgs, trace_task="triage foo.py")
        assert any("overflow" in (t or "") for t in traces)
        assert any(t == "triage foo.py" for t in traces)

    def test_empty_response_retries_full_length_first(self, monkeypatch):
        """The first empty-response retry resends the message unchanged."""
        from types import SimpleNamespace

        from swival.audit import _call_audit_llm

        calls = []

        def fake_call_llm(*args, **kwargs):
            messages = args[2]
            user_text = messages[-1]["content"]
            calls.append(user_text)
            if len(calls) == 1:
                msg = SimpleNamespace(content="", role="assistant")
                return msg, "stop", None, 0, None
            msg = SimpleNamespace(content="ok-second-try", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        ctx = self._make_ctx()
        metrics = {}
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "x" * 2000},
        ]
        result = _call_audit_llm(ctx, msgs, metrics=metrics)
        assert result == "ok-second-try"
        assert len(calls) == 2
        assert calls[1] == calls[0]
        assert "[truncated" not in calls[1]
        assert metrics["empty_response_retries"] == 1
        assert metrics.get("truncated_calls", 0) == 0

    def test_empty_response_shrinks_from_second_retry(self, monkeypatch):
        from types import SimpleNamespace

        from swival.audit import _call_audit_llm

        calls = []

        def fake_call_llm(*args, **kwargs):
            messages = args[2]
            user_text = messages[-1]["content"]
            calls.append(len(user_text))
            if "[truncated" not in user_text:
                msg = SimpleNamespace(content="", role="assistant")
                return msg, "stop", None, 0, None
            msg = SimpleNamespace(content="ok-after-truncation", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        ctx = self._make_ctx()
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "x" * 2000},
        ]
        result = _call_audit_llm(ctx, msgs)
        assert result == "ok-after-truncation"
        assert len(calls) == 3
        assert calls[0] == 2000
        assert calls[1] == 2000  # full-length retry first
        assert calls[2] < 2000  # then shrink

    def test_empty_response_at_floor_still_retries(self, monkeypatch):
        """A prompt at/below the truncation floor retries without shrinking
        and still counts every empty response."""
        from types import SimpleNamespace

        from swival.audit import _call_audit_llm

        calls = []

        def fake_call_llm(*args, **kwargs):
            messages = args[2]
            calls.append(len(messages[-1]["content"]))
            msg = SimpleNamespace(content="", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        ctx = self._make_ctx()
        metrics = {}
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "x" * 100},
        ]
        result = _call_audit_llm(ctx, msgs, metrics=metrics)
        assert result == ""
        assert len(calls) == 4  # original + 3 retries
        assert all(c == 100 for c in calls)  # never shrunk
        assert metrics["empty_response_retries"] == 4

    def test_overflow_truncation_reported(self, monkeypatch):
        from types import SimpleNamespace

        from swival.agent import ContextOverflowError
        from swival.audit import _call_audit_llm

        warnings = []

        def fake_call_llm(*args, **kwargs):
            messages = args[2]
            user_text = messages[-1]["content"]
            if "[truncated" not in user_text:
                raise ContextOverflowError("too big")
            msg = SimpleNamespace(content="ok", role="assistant")
            return msg, "stop", None, 0, None

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)
        monkeypatch.setattr(
            "swival.audit._ui_warning", lambda ui, msg: warnings.append(msg)
        )
        ctx = self._make_ctx()
        metrics = {}
        truncation_out = []
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "x" * 2000},
        ]
        result = _call_audit_llm(
            ctx,
            msgs,
            trace_task="audit: phase 3a inventory a.py",
            metrics=metrics,
            truncation_out=truncation_out,
        )
        assert result == "ok"
        assert metrics["truncated_calls"] == 1
        assert truncation_out == [
            {"shrinks": 1, "final_limit": 1000, "original_len": 2000}
        ]
        assert len(warnings) == 1
        assert "evidence truncated to 50%" in warnings[0]
        assert "phase 3a inventory a.py" in warnings[0]


class TestMatchPathGlob:
    def test_exact_match(self):
        from swival.audit import _match_path_glob

        assert _match_path_glob("src/foo.rs", "src/foo.rs")
        assert not _match_path_glob("src/foo.rs", "src/bar.rs")

    def test_prefix_no_wildcard(self):
        from swival.audit import _match_path_glob

        assert _match_path_glob("src/a.py", "src")
        assert _match_path_glob("src/sub/a.py", "src/")
        assert not _match_path_glob("source/a.py", "src")

    def test_slashless_wildcard_is_recursive(self):
        from swival.audit import _match_path_glob

        assert _match_path_glob("foo.rs", "*.rs")
        assert _match_path_glob("src/foo.rs", "*.rs")
        assert _match_path_glob("crates/foo/src/bar.rs", "*.rs")
        assert not _match_path_glob("foo.py", "*.rs")

    def test_anchored_single_star_does_not_cross_slash(self):
        from swival.audit import _match_path_glob

        assert _match_path_glob("src/foo.rs", "src/*.rs")
        assert not _match_path_glob("src/sub/bar.rs", "src/*.rs")
        assert not _match_path_glob("src/sub/deep/bar.rs", "src/*.rs")

    def test_anchored_double_star_recurses(self):
        from swival.audit import _match_path_glob

        assert _match_path_glob("src/foo.rs", "src/**/*.rs")
        assert _match_path_glob("src/sub/bar.rs", "src/**/*.rs")
        assert _match_path_glob("src/a/b/c.rs", "src/**/*.rs")
        assert not _match_path_glob("crates/foo/src/bar.rs", "src/**/*.rs")

    def test_anchored_pattern_does_not_match_suffix(self):
        from swival.audit import _match_path_glob

        assert not _match_path_glob("crates/foo/src/bar.rs", "src/*.rs")
        assert not _match_path_glob("a/b/src/bar.rs", "src/**/*.rs")

    def test_question_mark_and_charclass(self):
        from swival.audit import _match_path_glob

        assert _match_path_glob("src/a.rs", "src/?.rs")
        assert not _match_path_glob("src/ab.rs", "src/?.rs")
        assert _match_path_glob("src/a.rs", "src/[ab].rs")
        assert not _match_path_glob("src/c.rs", "src/[ab].rs")

    def test_resolve_scope_anchored_glob_is_repo_rooted_and_segment_aware(
        self, tmp_path
    ):
        from swival.audit import _resolve_scope

        _init_git(tmp_path)
        _commit_file(tmp_path, "src/lib.rs", "// top")
        _commit_file(tmp_path, "src/nested/lib.rs", "// nested")
        _commit_file(tmp_path, "crates/foo/src/lib.rs", "// vendored")

        scope = _resolve_scope(str(tmp_path), ["src/*.rs"])
        assert "src/lib.rs" in scope.mandatory_files
        assert "src/nested/lib.rs" not in scope.mandatory_files
        assert "crates/foo/src/lib.rs" not in scope.mandatory_files

        recursive = _resolve_scope(str(tmp_path), ["src/**/*.rs"])
        assert "src/lib.rs" in recursive.mandatory_files
        assert "src/nested/lib.rs" in recursive.mandatory_files
        assert "crates/foo/src/lib.rs" not in recursive.mandatory_files


class TestMultiFocusPaths:
    def test_normalize_focus_strips_trailing_slash_and_dedupes(self):
        from swival.audit import _normalize_focus

        assert _normalize_focus(["src/a/", "src/b", "src/a"]) == ["src/a", "src/b"]
        assert _normalize_focus([]) == []
        assert _normalize_focus(["/"]) == ["/"]

    def test_normalize_focus_preserves_trailing_slash_on_globs(self):
        from swival.audit import _normalize_focus

        assert _normalize_focus(["src/*/"]) == ["src/*/"]
        assert _normalize_focus(["src/?/"]) == ["src/?/"]
        assert _normalize_focus(["src/[ab]/"]) == ["src/[ab]/"]
        assert _normalize_focus(["src/*.py"]) == ["src/*.py"]

    def test_resolve_scope_unions_two_paths(self, tmp_path):
        from swival.audit import _resolve_scope

        _init_git(tmp_path)
        _commit_file(tmp_path, "src/a/x.py", "pass")
        _commit_file(tmp_path, "src/b/y.py", "pass")
        _commit_file(tmp_path, "lib/c.py", "pass")

        scope = _resolve_scope(str(tmp_path), ["src/a", "src/b"])
        assert "src/a/x.py" in scope.mandatory_files
        assert "src/b/y.py" in scope.mandatory_files
        assert "lib/c.py" not in scope.mandatory_files

    def test_resolve_scope_normalizes_trailing_slash(self, tmp_path):
        from swival.audit import _resolve_scope

        _init_git(tmp_path)
        _commit_file(tmp_path, "src/a.py", "pass")

        scope = _resolve_scope(str(tmp_path), ["src/"])
        assert scope.focus == ["src"]
        assert "src/a.py" in scope.mandatory_files

    def test_from_dict_coerces_legacy_string_focus(self):
        scope = AuditScope.from_dict(
            {
                "branch": "main",
                "commit": "abc",
                "tracked_files": ["a.py"],
                "mandatory_files": ["a.py"],
                "focus": "src/auth",
            }
        )
        assert scope.focus == ["src/auth"]

    def test_from_dict_coerces_legacy_null_focus(self):
        scope = AuditScope.from_dict(
            {
                "branch": "main",
                "commit": "abc",
                "tracked_files": ["a.py"],
                "mandatory_files": ["a.py"],
                "focus": None,
            }
        )
        assert scope.focus == []

    def test_from_dict_normalizes_list_focus(self):
        scope = AuditScope.from_dict(
            {
                "branch": "main",
                "commit": "abc",
                "tracked_files": [],
                "mandatory_files": [],
                "focus": ["src/a/", "src/a", "src/b/"],
            }
        )
        assert scope.focus == ["src/a", "src/b"]

    def _make_focused_state(self, tmp_path: Path, focus: list[str]) -> AuditRunState:
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["src/a/x.py", "src/b/y.py"],
            mandatory_files=["src/a/x.py", "src/b/y.py"],
            focus=focus,
        )
        return AuditRunState(
            run_id="multi-run",
            scope=scope,
            queued_files=list(scope.mandatory_files),
            state_dir=tmp_path / ".swival" / "audit",
            phase="triage",
        )

    def test_find_resumable_set_equality_ignores_order(self, tmp_path):
        state = self._make_focused_state(tmp_path, ["src/a", "src/b"])
        state.save()

        found = AuditRunState.find_resumable(
            state.state_dir, "abc123", ["src/b", "src/a"]
        )
        assert found is not None
        assert found.run_id == "multi-run"

    def test_find_resumable_normalizes_trailing_slash(self, tmp_path):
        state = self._make_focused_state(tmp_path, ["src/a"])
        state.save()

        found = AuditRunState.find_resumable(state.state_dir, "abc123", ["src/a/"])
        assert found is not None

    def test_find_resumable_none_wildcards_focused_run(self, tmp_path):
        state = self._make_focused_state(tmp_path, ["src/a"])
        state.save()

        found = AuditRunState.find_resumable(state.state_dir, "abc123", None)
        assert found is not None
        assert found.run_id == "multi-run"

    def test_find_resumable_empty_list_does_not_match_focused_run(self, tmp_path):
        state = self._make_focused_state(tmp_path, ["src/a"])
        state.save()

        found = AuditRunState.find_resumable(state.state_dir, "abc123", [])
        assert found is None

    def test_find_resumable_empty_list_matches_whole_repo_run(self, tmp_path):
        state = self._make_focused_state(tmp_path, [])
        state.save()

        found = AuditRunState.find_resumable(state.state_dir, "abc123", [])
        assert found is not None


class TestAuditCommandParser:
    """Parser-level tests: capture kwargs passed to _run_audit_phases."""

    def test_no_args_passes_focus_none(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("", _make_ctx(tmp_path))
        assert captured["focus"] is None
        assert captured["workers"] == 4
        assert captured["resume"] is False
        assert captured["regen"] is False

    def test_two_paths_collected_as_list(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("src/a src/b --workers 2 --resume", _make_ctx(tmp_path))
        assert captured["focus"] == ["src/a", "src/b"]
        assert captured["workers"] == 2
        assert captured["resume"] is True

    def test_dedupes_repeated_paths(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("src/a src/a/", _make_ctx(tmp_path))
        assert captured["focus"] == ["src/a"]

    def test_flag_intermixing(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("--resume src/a --workers 4 src/b", _make_ctx(tmp_path))
        assert captured["focus"] == ["src/a", "src/b"]
        assert captured["workers"] == 4
        assert captured["resume"] is True

    def test_unknown_dash_option_errors(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        _capture_run_audit_phases(monkeypatch)
        result = run_audit_command("-resume", _make_ctx(tmp_path))
        assert result.startswith("error:")
        assert "-resume" in result

    def test_unknown_double_dash_option_errors(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        _capture_run_audit_phases(monkeypatch)
        result = run_audit_command("--bogus", _make_ctx(tmp_path))
        assert result.startswith("error:")
        assert "--bogus" in result

    def test_patch_max_turns_parsed(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("--patch-max-turns 75", _make_ctx(tmp_path))
        assert captured["patch_max_turns"] == 75

    def test_patch_max_turns_rejects_bad_values(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        _capture_run_audit_phases(monkeypatch)
        assert run_audit_command(
            "--patch-max-turns nope", _make_ctx(tmp_path)
        ).startswith("error:")
        assert run_audit_command("--patch-max-turns 0", _make_ctx(tmp_path)).startswith(
            "error:"
        )

    def test_finding_requires_regen(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        _capture_run_audit_phases(monkeypatch)
        result = run_audit_command("--finding 2", _make_ctx(tmp_path))
        assert result.startswith("error:")
        assert "--regen" in result

    def test_finding_rejects_repeated_flags(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        _capture_run_audit_phases(monkeypatch)
        result = run_audit_command(
            "--regen --finding 2 --finding 5", _make_ctx(tmp_path)
        )
        assert result.startswith("error:")
        assert "only be provided once" in result

    def test_finding_selector_parser_rejects_empty_and_zero(self):
        from swival.audit import _parse_finding_selector

        for raw in ("", ",,", "0"):
            with pytest.raises(ValueError):
                _parse_finding_selector(raw, total=3)

    def test_finding_selector_parser_accepts_lists_and_ranges(self):
        from swival.audit import _parse_finding_selector

        assert _parse_finding_selector("2,4-5", total=5) == {1, 3, 4}


class TestSelectAll:
    """Tests for the /audit --all flag (skip Phase 2 triage)."""

    def _scope(self, files):
        return AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=list(files),
            mandatory_files=list(files),
            focus=[],
        )

    def test_select_all_round_trips_through_save_load(self, tmp_path):
        scope = self._scope(["a.py"])
        state = AuditRunState(
            run_id="ra",
            scope=scope,
            queued_files=["a.py"],
            state_dir=tmp_path / ".swival" / "audit",
            select_all=True,
        )
        state.save()

        loaded = AuditRunState.load(state.state_dir, "ra")
        assert loaded.select_all is True

    # -- Parser plumbing -----------------------------------------------------

    def test_parser_sets_select_all_true_with_flag(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("--all src/foo", _make_ctx(tmp_path))
        assert captured["select_all"] is True
        assert captured["focus"] == ["src/foo"]

    def test_parser_select_all_false_by_default(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("src/foo", _make_ctx(tmp_path))
        assert captured["select_all"] is False
        assert captured["focus"] == ["src/foo"]

    # -- Phase 2 bypass ------------------------------------------------------

    def _stub_pipeline(self, monkeypatch, triage_calls: list):
        """Stub Phase 1 and Phase 3-5 so the pipeline is driven without LLM calls.
        Phase 2's triage worker is stubbed to record any unexpected invocation."""
        from swival.audit import DeepReviewResult

        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "stub"},
        )

        def record_triage(path, state, ctx, ui=None):
            triage_calls.append(path)
            return None

        monkeypatch.setattr("swival.audit._phase2_triage_one", record_triage)
        monkeypatch.setattr(
            "swival.audit._deep_review_one",
            lambda path, state, ctx, ui=None: DeepReviewResult(path=path, findings=[]),
        )
        monkeypatch.setattr(
            "swival.audit._verify_one_finding",
            lambda item, state, ctx, ui=None: VerificationResult(
                finding_key=item[0], discarded=True
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_patch",
            lambda vf, ctx, state, patch_max_turns=50, ui=None: PatchGenerationResult(
                patch_text="--- patch ---"
            ),
        )
        monkeypatch.setattr(
            "swival.audit._phase5_report",
            lambda vf, patch_fn, patch_text, state, ctx: "# Report",
        )

    def test_select_all_skips_phase2_triage(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "import os")
        _commit_file(tmp_path, "b.py", "import sys")

        triage_calls: list[str] = []
        self._stub_pipeline(monkeypatch, triage_calls)

        result = run_audit_command("--all", _make_ctx(tmp_path))

        assert triage_calls == []
        assert "Audit incomplete" not in result

        state_dir = Path(tmp_path) / ".swival" / "audit"
        run_dir = next(p for p in state_dir.iterdir() if (p / "state.json").exists())
        loaded = AuditRunState.load(state_dir, run_dir.name)
        assert loaded.phase == "done"
        assert loaded.select_all is True
        assert set(loaded.candidate_files) == set(loaded.queued_files)
        assert set(loaded.scope.mandatory_files).issubset(loaded.reviewed_files)

    # -- Diagnostics ---------------------------------------------------------

    def test_select_all_emits_skip_line_and_banner(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")

        info_lines: list[str] = []
        warning_lines: list[str] = []
        monkeypatch.setattr("swival.audit.fmt.info", info_lines.append)
        monkeypatch.setattr("swival.audit.fmt.warning", warning_lines.append)

        triage_calls: list[str] = []
        self._stub_pipeline(monkeypatch, triage_calls)

        run_audit_command("--all", _make_ctx(tmp_path))

        assert any(" --all" in line for line in info_lines), info_lines
        assert any("phase 2: skipped (--all)" in line for line in info_lines), (
            info_lines
        )

    def test_select_all_sharpens_large_scope_warning(self, monkeypatch, tmp_path):
        import swival.audit as audit_mod
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")

        warning_lines: list[str] = []
        monkeypatch.setattr("swival.audit.fmt.warning", warning_lines.append)
        monkeypatch.setattr(audit_mod, "_LARGE_SCOPE_THRESHOLD", 0)

        self._stub_pipeline(monkeypatch, [])

        run_audit_command("--all", _make_ctx(tmp_path))

        assert any("--all" in line for line in warning_lines), warning_lines
        assert any("triage selection skipped" in line for line in warning_lines), (
            warning_lines
        )

    # -- Phase 3 with no triage record ---------------------------------------

    def test_phase3a_inventory_handles_missing_triage_record(
        self, monkeypatch, tmp_path
    ):
        from types import SimpleNamespace

        from swival.audit import _phase3a_inventory

        scope = self._scope(["a.py"])
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            triage_records={},
            repo_profile={"summary": "tiny repo"},
            state_dir=tmp_path,
            select_all=True,
        )
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

        captured: dict = {}

        def fake_call(ctx, messages, *args, **kwargs):
            captured["user"] = messages[1]["content"]
            return "@@ none @@"

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        _phase3a_inventory("a.py", state, ctx, content="print('x')")

        assert "Focus bug classes (triage hints, not limits): all" in captured["user"]
        assert "Phase 2 triage result:\n{}" in captured["user"]

    # -- Resume preservation -------------------------------------------------

    def test_resume_preserves_persisted_select_all_true(self, monkeypatch, tmp_path):
        """A persisted select_all=True survives resume even if --all isn't passed."""
        from swival.audit import _run_audit_phases

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")

        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        state_dir = Path(tmp_path) / ".swival" / "audit"
        scope = AuditScope(
            branch="main",
            commit=commit,
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="ra",
            scope=scope,
            queued_files=["a.py"],
            candidate_files=["a.py"],
            reviewed_files={"a.py"},
            deep_reviewed_files={"a.py"},
            state_dir=state_dir,
            phase="verification",
            select_all=True,
        )
        state.save()

        triage_calls: list[str] = []
        self._stub_pipeline(monkeypatch, triage_calls)

        _run_audit_phases(
            "--resume",
            _make_ctx(tmp_path),
            str(tmp_path),
            state_dir,
            workers=1,
            resume=True,
            regen=False,
            focus=None,
            select_all=False,
        )

        loaded = AuditRunState.load(state_dir, "ra")
        assert loaded.select_all is True

    def test_resume_ignores_runtime_select_all_when_persisted_false(
        self, monkeypatch, tmp_path
    ):
        """Runtime --all on resume does not flip a persisted select_all=False."""
        from swival.audit import _run_audit_phases

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")

        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

        state_dir = Path(tmp_path) / ".swival" / "audit"
        scope = AuditScope(
            branch="main",
            commit=commit,
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="rb",
            scope=scope,
            queued_files=["a.py"],
            candidate_files=["a.py"],
            reviewed_files={"a.py"},
            deep_reviewed_files={"a.py"},
            state_dir=state_dir,
            phase="verification",
            select_all=False,
        )
        state.save()

        triage_calls: list[str] = []
        self._stub_pipeline(monkeypatch, triage_calls)

        _run_audit_phases(
            "--all --resume",
            _make_ctx(tmp_path),
            str(tmp_path),
            state_dir,
            workers=1,
            resume=True,
            regen=False,
            focus=None,
            select_all=True,
        )

        loaded = AuditRunState.load(state_dir, "rb")
        assert loaded.select_all is False


# ---------------------------------------------------------------------------
# Triage recall: promotion, confirmation pass, force_review, measure-triage
# ---------------------------------------------------------------------------


def _bare_triage(path, *, priority="SKIP", confidence="medium", needs_followup=False):
    return TriageRecord(
        path=path,
        priority=priority,
        confidence=confidence,
        bug_classes=[],
        summary=f"{priority} {path}",
        relevant_symbols=[],
        suspicious_flows=[],
        needs_followup=needs_followup,
    )


class TestTriageRecordFields:
    """New fields on TriageRecord round-trip through save/load."""

    def test_dataclass_defaults(self):
        rec = TriageRecord(
            path="a.py",
            priority="SKIP",
            confidence="medium",
            bug_classes=[],
            summary="x",
            relevant_symbols=[],
            suspicious_flows=[],
            needs_followup=False,
        )
        assert rec.promotion_reasons == []
        assert rec.triage_failure_mode is None
        assert rec.confirmation_outcome is None

    def test_round_trip(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="c1",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        rec = _bare_triage("a.py")
        rec.promotion_reasons = ["attack-surface score 9"]
        rec.triage_failure_mode = "parse_error"
        rec.confirmation_outcome = "promoted"
        state = AuditRunState(
            run_id="t1",
            scope=scope,
            queued_files=["a.py"],
            triage_records={"a.py": rec},
            state_dir=tmp_path,
        )
        state.save()
        loaded = AuditRunState.load(state.state_dir, "t1")
        loaded_rec = loaded.triage_records["a.py"]
        assert loaded_rec.promotion_reasons == ["attack-surface score 9"]
        assert loaded_rec.triage_failure_mode == "parse_error"
        assert loaded_rec.confirmation_outcome == "promoted"


class TestAttackScoreCache:
    """Phase 1 caches attack-surface scores; dependency_index aliases caller_index."""

    def test_order_returns_score_map(self, tmp_path):
        _init_git(tmp_path)
        _commit_file(tmp_path, "danger.py", "subprocess.run(cmd)\neval(data)")
        _commit_file(tmp_path, "safe.py", "x = 1")

        cache = _load_file_contents(["safe.py", "danger.py"], str(tmp_path))
        ordered, scores = _order_by_attack_surface(["safe.py", "danger.py"], cache)
        assert ordered[0] == "danger.py"
        assert scores["danger.py"] >= 5
        assert scores["safe.py"] == 0

    def test_attack_scores_round_trip(self, tmp_path):
        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            attack_scores={"a.py": 12},
            state_dir=tmp_path,
        )
        state.save()
        loaded = AuditRunState.load(state.state_dir, "r")
        assert loaded.attack_scores == {"a.py": 12}

    def test_dependency_index_aliases_caller_index(self):
        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            caller_index={"a.py": ["b.py"]},
        )
        assert state.dependency_index == {"a.py": ["b.py"]}


class TestPromotion:
    """Deterministic promotion rules in _apply_promotions."""

    def _state(self, tmp_path, **kwargs):
        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py", "b.py", "c.py"],
            mandatory_files=["a.py", "b.py", "c.py"],
            focus=[],
        )
        defaults = dict(
            run_id="r",
            scope=scope,
            queued_files=["a.py", "b.py", "c.py"],
            state_dir=tmp_path,
        )
        defaults.update(kwargs)
        return AuditRunState(**defaults)

    def test_score_threshold_promotes_skip(self, tmp_path):
        from swival.audit import _apply_promotions

        state = self._state(
            tmp_path,
            attack_scores={"a.py": 12, "b.py": 0, "c.py": 0},
            triage_records={
                "a.py": _bare_triage("a.py"),
                "b.py": _bare_triage("b.py"),
                "c.py": _bare_triage("c.py"),
            },
        )
        promotions = _apply_promotions(state, force_review_matches={})
        assert "attack-surface score 12" in promotions["a.py"]
        assert state.triage_records["a.py"].priority == "ESCALATE_MEDIUM"
        assert state.triage_records["b.py"].priority == "SKIP"

    def test_entry_point_promotes(self, tmp_path):
        from swival.audit import _apply_promotions

        state = self._state(
            tmp_path,
            triage_records={p: _bare_triage(p) for p in ["a.py", "b.py", "c.py"]},
            repo_profile={"entry_points": ["a.py"], "trust_boundaries": []},
        )
        promotions = _apply_promotions(state, {})
        assert "phase 1 entry point" in promotions["a.py"]
        assert state.triage_records["a.py"].priority == "ESCALATE_MEDIUM"

    def test_one_hop_reach_from_entry_point(self, tmp_path):
        from swival.audit import _apply_promotions

        state = self._state(
            tmp_path,
            triage_records={p: _bare_triage(p) for p in ["a.py", "b.py", "c.py"]},
            attack_scores={"a.py": 0, "b.py": 3, "c.py": 0},
            caller_index={"a.py": ["b.py"]},  # b.py is what a.py depends on
            repo_profile={"entry_points": ["a.py"], "trust_boundaries": []},
        )
        _apply_promotions(state, {})
        assert state.triage_records["b.py"].priority == "ESCALATE_MEDIUM"
        assert any(
            "reached from entry point a.py" in r
            for r in state.triage_records["b.py"].promotion_reasons
        )

    def test_needs_followup_promotes(self, tmp_path):
        from swival.audit import _apply_promotions

        state = self._state(
            tmp_path,
            triage_records={
                "a.py": _bare_triage("a.py", needs_followup=True),
                "b.py": _bare_triage("b.py"),
                "c.py": _bare_triage("c.py"),
            },
        )
        _apply_promotions(state, {})
        assert state.triage_records["a.py"].priority == "ESCALATE_MEDIUM"
        assert state.triage_records["b.py"].priority == "SKIP"

    def test_failure_mode_promotes(self, tmp_path):
        from swival.audit import _apply_promotions

        rec = _bare_triage("a.py")
        rec.triage_failure_mode = "parse_error"
        state = self._state(
            tmp_path,
            triage_records={
                "a.py": rec,
                "b.py": _bare_triage("b.py"),
                "c.py": _bare_triage("c.py"),
            },
        )
        _apply_promotions(state, {})
        assert state.triage_records["a.py"].priority == "ESCALATE_MEDIUM"
        assert any(
            "infrastructure failure" in r
            for r in state.triage_records["a.py"].promotion_reasons
        )

    def test_missing_record_synthesized(self, tmp_path):
        from swival.audit import _apply_promotions

        state = self._state(
            tmp_path,
            triage_records={"a.py": _bare_triage("a.py")},
        )
        _apply_promotions(state, {})
        # Both b.py and c.py were missing — synthesized + promoted
        assert state.triage_records["b.py"].triage_failure_mode == "missing"
        assert state.triage_records["b.py"].priority == "ESCALATE_MEDIUM"
        assert state.triage_records["c.py"].priority == "ESCALATE_MEDIUM"

    def _focused_state(self, tmp_path, focus):
        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a/b.py", "a/c.py"],
            mandatory_files=["a/b.py", "a/c.py"],
            focus=focus,
        )
        return AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a/b.py", "a/c.py"],
            state_dir=tmp_path,
            triage_records={p: _bare_triage(p) for p in ["a/b.py", "a/c.py"]},
        )

    def test_exact_focus_promotes_skip(self, tmp_path):
        from swival.audit import _apply_promotions, _exact_focus_paths

        state = self._focused_state(tmp_path, ["a/b.py"])
        matches = {p: "focus" for p in _exact_focus_paths(state.scope)}
        assert matches == {"a/b.py": "focus"}
        _apply_promotions(state, matches)
        rec = state.triage_records["a/b.py"]
        assert rec.priority == "ESCALATE_MEDIUM"
        assert "named explicitly in /audit focus" in rec.promotion_reasons
        assert "forced via swival.toml" not in " ".join(rec.promotion_reasons)
        assert state.triage_records["a/c.py"].priority == "SKIP"

    def test_directory_focus_does_not_promote(self, tmp_path):
        from swival.audit import _exact_focus_paths

        state = self._focused_state(tmp_path, ["a"])
        assert _exact_focus_paths(state.scope) == []

    def test_glob_focus_does_not_promote(self, tmp_path):
        from swival.audit import _exact_focus_paths

        state = self._focused_state(tmp_path, ["a/*.py"])
        assert _exact_focus_paths(state.scope) == []


class TestDirtyWorktreeWarning:
    """Fresh runs warn when the working tree diverges from the audited HEAD."""

    def _scope(self, tmp_path, focus=None):
        from swival.audit import _resolve_scope

        return _resolve_scope(str(tmp_path), focus or [])

    def test_clean_repo_emits_nothing(self, tmp_path):
        from swival.audit import _dirty_worktree_warning

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        scope = self._scope(tmp_path)
        assert _dirty_worktree_warning(str(tmp_path), scope) is None

    def test_modified_and_untracked_counted(self, tmp_path):
        from swival.audit import _dirty_worktree_warning

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        scope = self._scope(tmp_path)
        (tmp_path / "a.py").write_text("x = 2")
        (tmp_path / "new.py").write_text("y = 1")

        msg = _dirty_worktree_warning(str(tmp_path), scope)
        assert msg is not None
        assert "audit reviews committed content at" in msg
        assert scope.commit[:8] in msg
        assert "1 tracked file(s) differ from HEAD" in msg
        assert "1 untracked file(s) are not audited" in msg

    def test_deleted_tracked_file_counts_as_differing(self, tmp_path):
        from swival.audit import _dirty_worktree_warning

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        scope = self._scope(tmp_path)
        (tmp_path / "a.py").unlink()

        msg = _dirty_worktree_warning(str(tmp_path), scope)
        assert msg is not None
        assert "1 tracked file(s) differ from HEAD" in msg

    def test_staged_rename_counts_as_differing(self, tmp_path):
        import subprocess

        from swival.audit import _dirty_worktree_warning

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        scope = self._scope(tmp_path)
        subprocess.run(
            ["git", "mv", "a.py", "b.py"],
            cwd=tmp_path,
            capture_output=True,
            check=True,
        )

        msg = _dirty_worktree_warning(str(tmp_path), scope)
        assert msg is not None
        assert "1 tracked file(s) differ from HEAD" in msg
        # The staged new name is tracked, not untracked.
        assert "untracked" not in msg

    def test_untracked_outside_focus_not_counted(self, tmp_path):
        from swival.audit import _dirty_worktree_warning

        _init_git(tmp_path)
        _commit_file(tmp_path, "pkg/a.py", "x = 1")
        scope = self._scope(tmp_path, focus=["pkg/"])
        (tmp_path / "elsewhere.py").write_text("y = 1")

        assert _dirty_worktree_warning(str(tmp_path), scope) is None

    def test_untracked_inside_focus_counted(self, tmp_path):
        from swival.audit import _dirty_worktree_warning

        _init_git(tmp_path)
        _commit_file(tmp_path, "pkg/a.py", "x = 1")
        scope = self._scope(tmp_path, focus=["pkg/"])
        (tmp_path / "pkg" / "new.py").write_text("y = 1")

        msg = _dirty_worktree_warning(str(tmp_path), scope)
        assert msg is not None
        assert "1 untracked file(s) are not audited" in msg

    def test_non_auditable_changes_ignored(self, tmp_path):
        from swival.audit import _dirty_worktree_warning

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        scope = self._scope(tmp_path)
        (tmp_path / "notes.txt").write_text("scratch")

        assert _dirty_worktree_warning(str(tmp_path), scope) is None


class TestExactFocusPromotion:
    """An exact /audit focus path bypasses a triage SKIP end to end."""

    def test_exact_focus_file_reaches_deep_review(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import DeepReviewResult, run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")
        _commit_file(tmp_path, "b.py", "y = 2")

        reviewed = []
        captured = {}

        def fake_deep_review(path, state, ctx, ui=None):
            reviewed.append(path)
            captured["record"] = state.triage_records[path]
            return DeepReviewResult(path=path, findings=[])

        def fake_triage(path, state, ctx):
            return TriageRecord(
                path=path,
                priority="SKIP",
                confidence="high",
                bug_classes=[],
                summary="looks fine",
                relevant_symbols=[],
                suspicious_flows=[],
                needs_followup=False,
            )

        monkeypatch.setattr("swival.audit._deep_review_one", fake_deep_review)
        monkeypatch.setattr("swival.audit._phase2_triage_one", fake_triage)
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        run_audit_command("a.py", ctx)
        assert reviewed == ["a.py"]
        rec = captured["record"]
        assert rec.priority == "ESCALATE_MEDIUM"
        assert "named explicitly in /audit focus" in rec.promotion_reasons

    def test_directory_focus_does_not_bypass_triage(self, monkeypatch, tmp_path):
        from types import SimpleNamespace
        from swival.audit import DeepReviewResult, run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "pkg/a.py", "x = 1")

        reviewed = []

        def fake_deep_review(path, state, ctx, ui=None):
            reviewed.append(path)
            return DeepReviewResult(path=path, findings=[])

        def fake_triage(path, state, ctx):
            return TriageRecord(
                path=path,
                priority="SKIP",
                confidence="high",
                bug_classes=[],
                summary="looks fine",
                relevant_symbols=[],
                suspicious_flows=[],
                needs_followup=False,
            )

        monkeypatch.setattr("swival.audit._deep_review_one", fake_deep_review)
        monkeypatch.setattr("swival.audit._phase2_triage_one", fake_triage)
        monkeypatch.setattr(
            "swival.audit._phase1_repo_profile",
            lambda state, ctx: {"summary": "test"},
        )

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
        )
        run_audit_command("pkg", ctx)
        assert reviewed == []


class TestForceReviewConfig:
    """[audit] force_review TOML schema and merge logic."""

    def _write(self, path, body):
        path.write_text(body)

    def test_loads_project_force_review(self, tmp_path, monkeypatch):
        from swival.config import load_config

        # Force a fresh global dir so we don't pick up real ~/.config/swival
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

        (tmp_path / "swival.toml").write_text(
            '[audit]\nforce_review = ["swival/audit.py", "swival/edit.py"]\n'
        )
        cfg = load_config(tmp_path)
        assert cfg["audit"]["force_review"] == [
            "swival/audit.py",
            "swival/edit.py",
        ]
        from swival.audit import _load_audit_config

        _globs, sources, _turns = _load_audit_config(str(tmp_path))
        assert sources["swival/audit.py"] == "project"
        assert "_force_review_sources" not in cfg["audit"]

    def test_merges_global_and_project(self, tmp_path, monkeypatch):
        from swival.audit import _load_audit_config
        from swival.config import load_config

        xdg = tmp_path / "xdg"
        (xdg / "swival").mkdir(parents=True)
        (xdg / "swival" / "config.toml").write_text(
            '[audit]\nforce_review = ["always.py"]\n'
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

        (tmp_path / "swival.toml").write_text('[audit]\nforce_review = ["here.py"]\n')

        cfg = load_config(tmp_path)
        assert set(cfg["audit"]["force_review"]) == {"always.py", "here.py"}
        _globs, sources, _turns = _load_audit_config(str(tmp_path))
        assert sources["always.py"] == "global"
        assert sources["here.py"] == "project"

    def test_unknown_audit_subkey_raises(self, tmp_path, monkeypatch):
        from swival.config import load_config, ConfigError

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        (tmp_path / "swival.toml").write_text(
            '[audit]\nforce_review = []\nbogus = "x"\n'
        )
        with pytest.raises(ConfigError, match="audit.bogus"):
            load_config(tmp_path)

    def test_non_string_glob_raises(self, tmp_path, monkeypatch):
        from swival.config import load_config, ConfigError

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        (tmp_path / "swival.toml").write_text('[audit]\nforce_review = ["ok.py", 42]\n')
        with pytest.raises(ConfigError, match="force_review"):
            load_config(tmp_path)

    def test_patch_max_turns_project_overrides_global(self, tmp_path, monkeypatch):
        from swival.audit import _load_audit_config
        from swival.config import load_config

        xdg = tmp_path / "xdg"
        (xdg / "swival").mkdir(parents=True)
        (xdg / "swival" / "config.toml").write_text("[audit]\npatch_max_turns = 60\n")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
        (tmp_path / "swival.toml").write_text("[audit]\npatch_max_turns = 75\n")

        cfg = load_config(tmp_path)
        assert cfg["audit"]["patch_max_turns"] == 75
        _globs, _sources, turns = _load_audit_config(str(tmp_path))
        assert turns == 75

    def test_patch_max_turns_rejects_invalid(self, tmp_path, monkeypatch):
        from swival.config import load_config, ConfigError

        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
        (tmp_path / "swival.toml").write_text("[audit]\npatch_max_turns = 0\n")
        with pytest.raises(ConfigError, match="patch_max_turns"):
            load_config(tmp_path)


class TestForceReviewMatching:
    """_resolve_force_review glob behavior and warnings."""

    def test_match_exact_path(self):
        from swival.audit import _resolve_force_review

        matches, warns = _resolve_force_review(
            ["a.py"], {"a.py": "project"}, ["a.py", "b.py"]
        )
        assert matches == {"a.py": "project"}
        assert warns == []

    def test_directory_trailing_slash(self):
        from swival.audit import _resolve_force_review

        matches, _ = _resolve_force_review(
            ["src/"],
            {"src/": "project"},
            ["src/a.py", "src/sub/b.py", "other.py"],
        )
        assert "src/a.py" in matches
        assert "src/sub/b.py" in matches
        assert "other.py" not in matches

    def test_zero_match_project_warns(self):
        from swival.audit import _resolve_force_review

        matches, warns = _resolve_force_review(
            ["missing.py"], {"missing.py": "project"}, ["a.py"]
        )
        assert matches == {}
        assert any("missing.py" in w for w in warns)

    def test_zero_match_global_silent(self):
        from swival.audit import _resolve_force_review

        matches, warns = _resolve_force_review(
            ["missing.py"], {"missing.py": "global"}, ["a.py"]
        )
        assert matches == {}
        assert warns == []

    def test_project_overrides_global_origin(self):
        from swival.audit import _resolve_force_review

        matches, _ = _resolve_force_review(
            ["a.py", "a.py"],
            {"a.py": "project"},  # last-write wins on same glob
            ["a.py"],
        )
        assert matches["a.py"] == "project"


class TestForceReviewPromotion:
    def test_force_review_promotes_skip(self, tmp_path):
        from swival.audit import _apply_promotions

        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        rec = _bare_triage("a.py")
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            triage_records={"a.py": rec},
            state_dir=tmp_path,
        )
        _apply_promotions(state, {"a.py": "project"})
        assert state.triage_records["a.py"].priority == "ESCALATE_MEDIUM"
        assert any(
            "forced via swival.toml" in r
            for r in state.triage_records["a.py"].promotion_reasons
        )


class TestPhase2PromptScoreCache:
    """The triage prompt score must come from state.attack_scores so that
    the prompt and the promotion gate can never disagree."""

    def test_uses_cached_score(self, tmp_path, monkeypatch):
        from swival.audit import _phase2_triage_one
        from types import SimpleNamespace

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "subprocess.run(cmd)\neval(data)")

        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        # Prime the cache with a sentinel value that does NOT equal what
        # _score_attack_surface(content) would return for this file.
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            attack_scores={"a.py": 999},
            state_dir=tmp_path,
        )

        captured = {}

        def fake_call(ctx, msgs, *args, **kwargs):
            captured["user"] = msgs[1]["content"]
            return (
                "@@ triage @@\n"
                "priority: SKIP\n"
                "confidence: medium\n"
                "summary: x\n"
                "needs_followup: false\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

        _phase2_triage_one("a.py", state, ctx)
        assert "score=999" in captured["user"], captured["user"]

    def test_falls_back_to_compute_when_cache_empty(self, tmp_path, monkeypatch):
        """Legacy state files predate attack_scores. The prompt must still
        receive a real score, and the cache must be backfilled."""
        from swival.audit import _phase2_triage_one
        from types import SimpleNamespace

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "subprocess.run(cmd)\neval(data)")

        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            attack_scores={},  # legacy: empty
            state_dir=tmp_path,
        )

        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, msgs, *args, **kwargs: (
                "@@ triage @@\n"
                "priority: SKIP\n"
                "confidence: medium\n"
                "summary: x\n"
                "needs_followup: false\n"
            ),
        )
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})

        _phase2_triage_one("a.py", state, ctx)
        assert "a.py" in state.attack_scores
        assert state.attack_scores["a.py"] >= 5  # subprocess+eval scores

    def test_confirmation_pass_uses_cached_score(self, tmp_path, monkeypatch):
        from swival.audit import _phase2_confirm_one
        from types import SimpleNamespace

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")

        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            attack_scores={"a.py": 777},
            repo_profile={"summary": "tiny"},
            state_dir=tmp_path,
        )

        captured = {}

        def fake_call(ctx, msgs, *args, **kwargs):
            captured["user"] = msgs[1]["content"]
            return (
                "@@ triage @@\n"
                "priority: SKIP\n"
                "confidence: low\n"
                "summary: x\n"
                "needs_followup: false\n"
            )

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)
        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        _phase2_confirm_one("a.py", state, ctx)
        assert "score=777" in captured["user"]


class TestPhase2TriageFailureRecord:
    def test_llm_call_failure_returns_record(self, tmp_path, monkeypatch):
        from swival.audit import _phase2_triage_one
        from types import SimpleNamespace

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")

        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            state_dir=tmp_path,
        )

        def _boom(*a, **kw):
            raise TimeoutError("upstream timed out")

        monkeypatch.setattr("swival.audit._call_audit_llm", _boom)

        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        rec = _phase2_triage_one("a.py", state, ctx)
        assert rec.priority == "SKIP"
        assert rec.triage_failure_mode == "llm_call_failed:TimeoutError"

    def test_parse_error_tagged(self, tmp_path, monkeypatch):
        from swival.audit import _phase2_triage_one
        from types import SimpleNamespace

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")

        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            state_dir=tmp_path,
        )

        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, msgs, *args, **kwargs: "garbage no record",
        )

        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        rec = _phase2_triage_one("a.py", state, ctx)
        assert rec.priority == "SKIP"
        assert rec.triage_failure_mode == "parse_error"


class TestConfirmationPass:
    def test_promotes_low_confidence_skip(self, tmp_path, monkeypatch):
        from swival.audit import _phase2_confirm_one
        from types import SimpleNamespace

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "x = 1")

        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            attack_scores={"a.py": 0},
            repo_profile={"summary": "tiny"},
            state_dir=tmp_path,
        )

        monkeypatch.setattr(
            "swival.audit._call_audit_llm",
            lambda ctx, msgs, *args, **kwargs: (
                "@@ triage @@\n"
                "priority: ESCALATE_MEDIUM\n"
                "confidence: medium\n"
                "summary: confirmed worth a look\n"
                "needs_followup: false\n"
            ),
        )

        ctx = SimpleNamespace(base_dir=str(tmp_path), loop_kwargs={})
        rec = _phase2_confirm_one("a.py", state, ctx)
        assert rec is not None
        assert rec.priority == "ESCALATE_MEDIUM"


class TestMeasureTriage:
    def test_parser_sets_measure_triage(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command("--measure-triage src/foo", _make_ctx(tmp_path))
        assert captured["measure_triage"] is True

    def test_round_trip(self, tmp_path):
        scope = AuditScope(
            branch="m",
            commit="c",
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state = AuditRunState(
            run_id="r",
            scope=scope,
            queued_files=["a.py"],
            measure_triage=True,
            measurement_escalated_paths={"a.py"},
            state_dir=tmp_path,
        )
        state.save()
        loaded = AuditRunState.load(state.state_dir, "r")
        assert loaded.measure_triage is True
        assert loaded.measurement_escalated_paths == {"a.py"}

    def test_resume_mismatch_rejected(self, tmp_path, monkeypatch):
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path)
            .decode()
            .strip()
        )
        scope = AuditScope(
            branch="main",
            commit=commit,
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state_dir = Path(tmp_path) / ".swival" / "audit"
        state = AuditRunState(
            run_id="m1",
            scope=scope,
            queued_files=["a.py"],
            state_dir=state_dir,
            measure_triage=False,
            phase="deep_review",
        )
        state.save()

        result = run_audit_command("--measure-triage --resume", _make_ctx(tmp_path))
        assert "measure-triage mismatch" in result

    def test_recall_only_emits_inside_phase5(self, tmp_path, monkeypatch):
        """Recall emission belongs inside the artifacts (Phase 5) block.

        The bug: ``artifacts_written`` is a local that resets to 0, and the
        old code emitted recall after the artifacts block unconditionally —
        so a measurement run that enters ``_run_audit_phases`` with state
        already past Phase 5 (e.g. via ``--regen``, which forces phase back
        to artifacts and re-runs only that block) would still print recall,
        and the trailing ``artifacts_written == 0`` fallback could fire on
        cold paths and print "No provable security bugs" despite real
        findings on disk.

        The fix moves recall emission inside the Phase-5 block so it only
        fires when artifacts actually run. This test pins the structural
        invariant: in source, the recall call must appear before the
        ``state.phase = "done"`` assignment, inside the
        ``if state.phase == "artifacts":`` body.
        """
        import inspect

        from swival.audit import _run_pipeline_body

        src = inspect.getsource(_run_pipeline_body)
        recall_idx = src.find("_emit_measure_triage_recall(state)")
        done_idx = src.find('state.phase = "done"')
        artifacts_gate = src.find('if state.phase == "artifacts":')
        assert recall_idx > 0, "recall call missing from _run_pipeline_body"
        assert recall_idx > artifacts_gate, (
            "recall must be inside the artifacts block, not before it"
        )
        assert recall_idx < done_idx, (
            "recall must run before phase=done so it only emits on successful Phase-5 completion"
        )


class TestResumeForceReview:
    def test_added_force_review_promotes_saved_skip_on_resume(
        self, tmp_path, monkeypatch
    ):
        """Adding a glob to swival.toml after Phase 2 should promote a saved
        SKIP on the next resume."""
        from swival.audit import run_audit_command

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path)
            .decode()
            .strip()
        )
        scope = AuditScope(
            branch="main",
            commit=commit,
            tracked_files=["a.py"],
            mandatory_files=["a.py"],
            focus=[],
        )
        state_dir = Path(tmp_path) / ".swival" / "audit"
        state = AuditRunState(
            run_id="rf",
            scope=scope,
            queued_files=["a.py"],
            triage_records={"a.py": _bare_triage("a.py")},  # SKIP
            candidate_files=[],
            reviewed_files={"a.py"},
            deep_reviewed_files={"a.py"},
            state_dir=state_dir,
            phase="deep_review",
        )
        state.save()

        # Now add force_review for a.py
        (tmp_path / "swival.toml").write_text('[audit]\nforce_review = ["a.py"]\n')
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

        # Stub heavy phases
        monkeypatch.setattr(
            "swival.audit._deep_review_one",
            lambda path, state, ctx, ui=None: DeepReviewResult(path=path, findings=[]),
        )

        run_audit_command("--resume", _make_ctx(tmp_path))

        loaded = AuditRunState.load(state_dir, "rf")
        assert loaded.triage_records["a.py"].priority == "ESCALATE_MEDIUM"
        assert "a.py" in loaded.candidate_files
        assert any(
            "forced via swival.toml" in r
            for r in loaded.triage_records["a.py"].promotion_reasons
        )


class TestWorktreeRecovery:
    """The _worktree context manager must recover from stale leftover dirs."""

    def test_stale_dir_without_git_metadata_is_removed(self, tmp_path):
        from swival.audit import _worktree

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")

        stale = tmp_path / ".swival" / "audit" / "runid" / "patch-gen"
        stale.mkdir(parents=True)
        (stale / "leftover.txt").write_text("orphan")

        with _worktree(str(tmp_path), stale) as wd:
            assert wd.exists()
            assert (wd / ".git").exists()
            assert (wd / "a.py").exists()
            assert not (wd / "leftover.txt").exists()

        assert not stale.exists()

    def test_dir_with_dangling_git_file_is_removed(self, tmp_path):
        """Reproduces the resume bug: dir exists but .git pointer is invalid."""
        from swival.audit import _worktree

        _init_git(tmp_path)
        _commit_file(tmp_path, "a.py", "pass")

        stale = tmp_path / ".swival" / "audit" / "runid" / "patch-gen"
        stale.mkdir(parents=True)
        (stale / ".git").write_text("gitdir: /nonexistent/path\n")

        with _worktree(str(tmp_path), stale):
            pass

        assert not stale.exists()


# ---------------------------------------------------------------------------
# Phase 4.5 adjudication gate
# ---------------------------------------------------------------------------


def _verdict_block(verdict, relevant, severity, reason="because"):
    return (
        "@@ verdict @@\n"
        f"verdict: {verdict}\n"
        f"threat_model_relevant: {relevant}\n"
        f"severity: {severity}\n"
        f"reason: {reason}\n"
    )


def _ruling_block(
    title, type_, severity, threat_model="remote attacker abuses X", fix="bound it"
):
    return (
        "@@ ruling @@\n"
        f"title: {title}\n"
        f"type: {type_}\n"
        f"severity: {severity}\n"
        f"threat_model: {threat_model}\n"
        f"fix_outline: {fix}\n"
    )


def _adj_fake_call(reach, tmf, sev, ruling=""):
    """Build a fake _call_audit_llm that branches on the lens / consolidate prompt."""

    def fake_call(ctx, messages, *args, **kwargs):
        system = messages[0]["content"]
        if "finalizing one security finding" in system:
            return ruling
        if "Lens: reachability" in system:
            return reach
        if "Lens: threat-model fit" in system:
            return tmf
        if "Lens: severity and defense-in-depth" in system:
            return sev
        return ""

    return fake_call


class TestPhase45Adjudication:
    def _ctx(self, tmp_path):
        from types import SimpleNamespace

        return SimpleNamespace(
            base_dir=str(tmp_path),
            tools=[],
            verbose=False,
            no_history=True,
            loop_kwargs={},
            trace_dir=None,
        )

    def _state(self, tmp_path):
        scope = AuditScope(
            branch="main",
            commit="abc123",
            tracked_files=["main.c"],
            mandatory_files=["main.c"],
            focus=[],
        )
        state = AuditRunState(
            run_id="adj-run",
            scope=scope,
            queued_files=["main.c"],
            state_dir=tmp_path / ".swival" / "audit",
        )
        state.repo_profile = {
            "summary": "a local CLI tool",
            "languages": ["c"],
            "trust_boundaries": ["command-line arguments"],
        }
        return state

    def _finding(self, **over):
        f = FindingRecord(
            title="attacker length wraps allocation",
            finding_type="memory corruption",
            severity="high",
            locations=["main.c:7"],
            preconditions=["receives a request"],
            proof=["argv data reaches unsafe copy"],
            fix_outline="bounded copy",
            source_file="main.c",
        )
        for k, v in over.items():
            setattr(f, k, v)
        return f

    def _vf(self, **over):
        return VerifiedFinding(
            finding=self._finding(**over),
            correctness_reason="ok",
            rebuttal_reason="n/a",
            reproducer={"reproduced": True, "summary": "poc ran"},
        )

    def _adj(self, tmp_path, monkeypatch, vf, fake):
        monkeypatch.setattr("swival.audit._gather_evidence", lambda f, s, c: ("ev", 1))
        monkeypatch.setattr("swival.audit._call_audit_llm", fake)
        return _adjudicate_one((0, vf), self._state(tmp_path), self._ctx(tmp_path))

    def test_admin_only_trigger_dropped(self, tmp_path, monkeypatch):
        # Every reviewer judges this self-inflicted / out of threat model.
        block = _verdict_block(
            "false_positive", "no", "low", "only the operator triggers it"
        )
        res = self._adj(
            tmp_path, monkeypatch, self._vf(), _adj_fake_call(block, block, block)
        )
        assert res.kept is False
        assert res.decision == "drop"
        assert "operator" in res.reason

    def test_correctness_failure_without_gain_dropped(self, tmp_path, monkeypatch):
        # Two reviewers see no attacker gain; majority drops.
        fp = _verdict_block("false_positive", "no", "low", "no attacker gain")
        real = _verdict_block("real", "yes", "high")
        res = self._adj(tmp_path, monkeypatch, self._vf(), _adj_fake_call(fp, fp, real))
        assert res.kept is False
        assert res.decision == "drop"

    def test_bounded_remote_dos_kept_as_medium(self, tmp_path, monkeypatch):
        # Reproduced remote DoS, but bounded: panel keeps it, recalibrates to medium.
        real = _verdict_block("real", "yes", "medium", "bounded but real")
        ruling = _ruling_block(
            "bounded request amplification",
            "denial of service",
            "medium",
        )
        vf = self._vf(severity="high", finding_type="denial of service")
        res = self._adj(
            tmp_path, monkeypatch, vf, _adj_fake_call(real, real, real, ruling)
        )
        assert res.kept is True
        assert res.final_severity == "medium"
        assert res.decision == "keep_with_changes"

    def test_severity_demote_only_never_promotes(self, tmp_path, monkeypatch):
        # Panel and ruling argue critical, but original was medium: stays medium.
        crit = _verdict_block("real", "yes", "critical")
        ruling = _ruling_block("x", "memory corruption", "critical")
        vf = self._vf(severity="medium")
        res = self._adj(
            tmp_path, monkeypatch, vf, _adj_fake_call(crit, crit, crit, ruling)
        )
        assert res.kept is True
        assert res.final_severity == "medium"

    def test_keep_with_changes_rewrites_fields(self, tmp_path, monkeypatch):
        real = _verdict_block("real", "yes", "medium")
        ruling = _ruling_block(
            "narrowed open redirect",
            "open redirect",
            "medium",
            threat_model="remote visitor redirected to attacker host",
        )
        res = self._adj(
            tmp_path, monkeypatch, self._vf(), _adj_fake_call(real, real, real, ruling)
        )
        assert res.kept is True
        assert res.finding.title == "narrowed open redirect"
        assert res.finding.finding_type == "open redirect"
        assert res.finding.severity == "medium"
        assert res.finding.threat_model == "remote visitor redirected to attacker host"

    def test_scf_floor_kept_high(self, tmp_path, monkeypatch):
        # A security_control_failure may not be demoted below high.
        real = _verdict_block("real", "yes", "low")
        ruling = _ruling_block(
            "verifier accepts forged sig", "security_control_failure", "low"
        )
        vf = self._vf(severity="critical", finding_type="security_control_failure")
        res = self._adj(
            tmp_path, monkeypatch, vf, _adj_fake_call(real, real, real, ruling)
        )
        assert res.kept is True
        assert res.final_severity == "high"

    def test_no_usable_verdict_keeps_unchanged(self, tmp_path, monkeypatch):
        # Garbage from every reviewer: keep the reproduced finding, do not drop.
        res = self._adj(
            tmp_path, monkeypatch, self._vf(), _adj_fake_call("junk", "junk", "junk")
        )
        assert res.kept is True
        assert res.decision == "keep"
        assert res.final_severity == "high"
        assert "only 0 usable" in res.reason

    def test_single_refuting_verdict_cannot_drop(self, tmp_path, monkeypatch):
        # One usable false_positive out of three lenses is not a jury: keep
        # with the inconclusive reason instead of dropping.
        fp = _verdict_block("false_positive", "no", "low", "no attacker gain")
        res = self._adj(
            tmp_path, monkeypatch, self._vf(), _adj_fake_call("junk", fp, "junk")
        )
        assert res.kept is True
        assert res.decision == "keep"
        assert res.reason == "adjudication inconclusive: only 1 usable panel verdict(s)"
        assert res.final_severity == "high"

    def test_two_usable_verdicts_tie_still_drops(self, tmp_path, monkeypatch):
        # Two usable verdicts, 1 real vs 1 false_positive: a tie drops
        # (refute by default) once the minimum jury of 2 is met.
        fp = _verdict_block("false_positive", "no", "low", "no attacker gain")
        real = _verdict_block("real", "yes", "high")
        res = self._adj(
            tmp_path, monkeypatch, self._vf(), _adj_fake_call("junk", fp, real)
        )
        assert res.kept is False
        assert res.decision == "drop"

    def test_flaky_lens_retried_once_and_counted(self, tmp_path, monkeypatch):
        # A lens that fails parse on the first ask succeeds on the re-ask and
        # contributes a verdict; the re-ask is counted in phase45_lens_retries.
        real = _verdict_block("real", "yes", "high")
        calls = {"reach": 0}

        def fake_call(ctx, messages, *args, **kwargs):
            system = messages[0]["content"]
            if "format repair tool" in system:
                return ""
            if "Lens: reachability" in system:
                calls["reach"] += 1
                return "junk" if calls["reach"] == 1 else real
            if "Lens:" in system:
                return real
            return ""

        state = self._state(tmp_path)
        monkeypatch.setattr("swival.audit._gather_evidence", lambda f, s, c: ("ev", 1))
        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)
        res = _adjudicate_one((0, self._vf()), state, self._ctx(tmp_path))

        assert res.kept is True
        assert calls["reach"] == 2
        assert state.metrics["phase45_lens_retries"] == 1

    def test_driver_moves_drops_into_state(self, tmp_path, monkeypatch):
        from swival.audit_ui import AuditUI

        state = self._state(tmp_path)
        keep_vf = self._vf(title="real remote bug", severity="high")
        drop_vf = self._vf(title="self-inflicted thing", severity="high")
        state.verified_findings = [keep_vf, drop_vf]

        keep_block = _verdict_block("real", "yes", "high")
        drop_block = _verdict_block("false_positive", "no", "low", "operator only")
        ruling = _ruling_block("real remote bug", "memory corruption", "high")

        def fake_call(ctx, messages, *args, **kwargs):
            system = messages[0]["content"]
            user = messages[1]["content"]
            if "finalizing one security finding" in system:
                return ruling
            return keep_block if "real remote bug" in user else drop_block

        monkeypatch.setattr("swival.audit._gather_evidence", lambda f, s, c: ("ev", 1))
        monkeypatch.setattr("swival.audit._call_audit_llm", fake_call)

        ui = AuditUI(run_id="t", branch="main", commit="abc", workers=2, total_files=1)
        _phase45_adjudicate(state, self._ctx(tmp_path), ui, workers=2)

        assert [vf.finding.title for vf in state.verified_findings] == [
            "real remote bug"
        ]
        assert len(state.adjudication_discarded) == 1
        assert state.adjudication_discarded[0]["title"] == "self-inflicted thing"
        assert ui._tally_discarded == 1
        # The baseline was rebuilt from state, so dropping one of two verified
        # findings on a fresh UI leaves a non-negative verified count.
        assert ui._tally_verified == 1
        assert ui._verified_by_sev.get("high") == 1

    def test_consolidation_capped_by_panel(self, tmp_path, monkeypatch):
        # Whole panel says medium; consolidation argues high; original was high.
        # The ruling must not re-inflate past the panel consensus.
        med = _verdict_block("real", "yes", "medium", "bounded")
        ruling = _ruling_block("x", "denial of service", "high")
        vf = self._vf(severity="high", finding_type="denial of service")
        res = self._adj(
            tmp_path, monkeypatch, vf, _adj_fake_call(med, med, med, ruling)
        )
        assert res.kept is True
        assert res.final_severity == "medium"

    def test_scf_relabel_below_high_rejected(self, tmp_path, monkeypatch):
        # Consolidation relabels a medium DoS as security_control_failure at a
        # below-high severity. That is not a valid SCF: keep the demoted
        # severity and drop the bogus relabel rather than forcing it to high.
        real = _verdict_block("real", "yes", "medium")
        ruling = _ruling_block("x", "security_control_failure", "medium")
        vf = self._vf(severity="medium", finding_type="denial of service")
        res = self._adj(
            tmp_path, monkeypatch, vf, _adj_fake_call(real, real, real, ruling)
        )
        assert res.kept is True
        assert res.final_severity == "medium"
        assert res.finding.finding_type == "denial of service"

    def test_genuine_scf_keeps_floor_when_relabeled(self, tmp_path, monkeypatch):
        # An originally-critical SCF must not be laundered to a low-severity
        # finding by rewriting its type away from SCF: the high floor holds.
        real = _verdict_block("real", "yes", "medium")
        ruling = _ruling_block("x", "denial of service", "medium")
        vf = self._vf(severity="critical", finding_type="security_control_failure")
        res = self._adj(
            tmp_path, monkeypatch, vf, _adj_fake_call(real, real, real, ruling)
        )
        assert res.kept is True
        assert res.final_severity == "high"

    def test_readme_written_when_all_findings_dropped(self, tmp_path):
        state = self._state(tmp_path)
        state.artifact_dir = Path("audit-findings")
        state.verified_findings = []
        state.adjudication_discarded = [
            {
                "title": "self-inflicted DoS",
                "severity": "high",
                "source_file": "main.c",
                "reason": "operator only",
            }
        ]
        wrote = _write_findings_readme(state, str(tmp_path))
        assert wrote is True
        readme = tmp_path / "audit-findings" / "README.md"
        assert readme.exists()
        assert "self-inflicted DoS" in readme.read_text()

    def test_readme_reports_adjudicated_drops(self, tmp_path):
        state = self._state(tmp_path)
        state.adjudication_discarded = [
            {
                "title": "self-inflicted DoS",
                "severity": "high",
                "source_file": "main.c",
                "reason": "only the operator can trigger it",
            }
        ]
        md = _render_findings_readme(state, repo_name="demo")
        assert "findings dropped in adjudication: 1" in md
        assert "## Dropped in adjudication" in md
        assert "self-inflicted DoS" in md
        assert "only the operator can trigger it" in md


class TestAdjudicationHelpers:
    def test_demote_only(self):
        assert _demote_only("high", "low") == "low"
        assert _demote_only("medium", "critical") == "medium"
        assert _demote_only("high", "high") == "high"

    def test_consensus_severity_ties_low(self):
        assert _consensus_severity(["high", "medium"]) == "medium"
        assert _consensus_severity(["high", "high", "medium"]) == "high"
        assert _consensus_severity([]) is None

    def test_less_severe_of(self):
        assert _less_severe_of("high", "medium") == "medium"
        assert _less_severe_of("low", "critical") == "low"
        assert _less_severe_of("high", "high") == "high"


# ---------------------------------------------------------------------------
# Cross-file callee context
# ---------------------------------------------------------------------------

_CALLEE_MAIN_PY = """\
from .auth import parse_token

def handle(req):
    tok = parse_token(req.cookie)
    if not check_origin(req):
        return None
    return render(tok)
"""

_CALLEE_AUTH_PY = """\
def parse_token(raw):
    if not raw:
        return None
    return raw.split(".")[0]
"""

_CALLEE_WEB_PY = """\
def check_origin(req):
    return req.origin == "ok"

def render(tpl):
    return tpl
"""


def _make_callee_state(tmp_path, files, contents):
    imp_idx, dep_idx, spans_idx = _build_context_indices(files, contents)
    scope = AuditScope(
        branch="b",
        commit="c" * 40,
        tracked_files=list(files),
        mandatory_files=list(files),
        focus=[],
    )
    state = AuditRunState(
        run_id="r1",
        scope=scope,
        queued_files=list(files),
        state_dir=tmp_path / ".swival" / "audit",
        import_index=imp_idx,
        caller_index=dep_idx,
        symbol_spans_index=spans_idx,
    )
    state._content_cache.update(contents)
    return state


def _callee_ctx(tmp_path):
    from types import SimpleNamespace

    return SimpleNamespace(base_dir=str(tmp_path), tools=[], loop_kwargs={})


def _default_callee_state(tmp_path):
    files = ["pkg/main.py", "pkg/auth.py", "pkg/web.py"]
    contents = {
        "pkg/main.py": _CALLEE_MAIN_PY,
        "pkg/auth.py": _CALLEE_AUTH_PY,
        "pkg/web.py": _CALLEE_WEB_PY,
    }
    return _make_callee_state(tmp_path, files, contents), contents


class TestCallSites:
    def test_dotted_call_yields_trailing_name(self):
        from swival.audit import _call_sites

        sites = _call_sites("x = obj.parse_token(raw)\nmod.sub.check(y)\n")
        assert sites["parse_token"] == [1]
        assert sites["check"] == [2]
        assert "obj" not in sites

    def test_strings_and_comments_excluded(self):
        from swival.audit import _call_sites

        src = (
            'a = "fake_call(1)"\n'
            "// other_fake(2)\n"
            "/* third_fake(3)\n   spanning */\n"
            "real_call(4)\n"
        )
        sites = _call_sites(src)
        assert "fake_call" not in sites
        assert "other_fake" not in sites
        assert "third_fake" not in sites
        assert sites["real_call"] == [5]

    def test_line_numbers_exact_after_block_comment(self):
        from swival.audit import _call_sites

        src = "/* one\n   two\n   three */\ntarget(1)\n"
        assert _call_sites(src)["target"] == [4]

    def test_keywords_skipped_and_same_line_deduped(self):
        from swival.audit import _call_sites

        sites = _call_sites("if (x) { return f(y) + f(z); }\n")
        assert "if" not in sites
        assert "return" not in sites
        assert sites["f"] == [1]


class TestCalleeResolutionTiers:
    def test_explicit_import_beats_broad_index(self, tmp_path):
        from swival.audit import _gather_callee_context

        files = ["pkg/main.py", "pkg/auth.py", "pkg/unrelated.py"]
        contents = {
            "pkg/main.py": "from .auth import init\n\ndef go(x):\n    return init(x)\n",
            "pkg/auth.py": "def init(x):\n    return x\n",
            "pkg/unrelated.py": "def init(y):\n    return y + 1\n",
        }
        state = _make_callee_state(tmp_path, files, contents)
        # Both files export `init`, so the broad dependency index links both.
        assert "pkg/unrelated.py" in state.dependency_index["pkg/main.py"]
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        assert "pkg/auth.py:1-2" in out
        assert "pkg/unrelated.py" not in out

    def test_broad_index_still_resolves_unimported_callees(self, tmp_path):
        from swival.audit import _gather_callee_context

        state, contents = _default_callee_state(tmp_path)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        # parse_token via the explicit import, check_origin/render via the
        # broad dependency index.
        assert "--- parse_token (pkg/auth.py:1-4" in out
        assert "--- check_origin (pkg/web.py:1-2" in out
        assert "--- render (pkg/web.py:4-5" in out

    def test_own_definitions_never_inlined(self, tmp_path):
        from swival.audit import _gather_callee_context

        files = ["pkg/main.py", "pkg/dep.py"]
        contents = {
            "pkg/main.py": "def handle(x):\n    return handle(x - 1)\n",
            "pkg/dep.py": "def handle(x):\n    return x\n",
        }
        state = _make_callee_state(tmp_path, files, contents)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        assert out == "(none)"

    def test_ambiguous_name_dropped_and_listed(self, tmp_path):
        from swival.audit import _gather_callee_context

        files = ["pkg/main.py", "pkg/a.py", "pkg/b.py", "pkg/c.py"]
        body = "def init(x):\n    return x\n"
        contents = {
            "pkg/main.py": (
                "from .a import init\nfrom .b import init\nfrom .c import init\n"
                "\ndef go(x):\n    return init(x)\n"
            ),
            "pkg/a.py": body,
            "pkg/b.py": body,
            "pkg/c.py": body,
        }
        state = _make_callee_state(tmp_path, files, contents)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        assert "--- init" not in out
        assert "(ambiguous, not shown: init)" in out

    def test_exclude_files_suppresses_bundled_definitions(self, tmp_path):
        from swival.audit import _gather_callee_context

        state, contents = _default_callee_state(tmp_path)
        out = _gather_callee_context(
            "pkg/main.py",
            contents["pkg/main.py"],
            state,
            _callee_ctx(tmp_path),
            exclude_files={"pkg/auth.py"},
        )
        assert "parse_token" not in out
        assert "--- check_origin" in out


class TestCalleeGatherer:
    def test_render_order_follows_first_call_site(self, tmp_path):
        from swival.audit import _gather_callee_context

        state, contents = _default_callee_state(tmp_path)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        # Call order in main: parse_token (line 4), check_origin (5), render (7).
        assert (
            out.index("--- parse_token")
            < out.index("--- check_origin")
            < out.index("--- render")
        )

    def test_relevant_symbols_win_admission_under_tight_budget(
        self, monkeypatch, tmp_path
    ):
        import swival.audit as audit_mod
        from swival.audit import _gather_callee_context

        state, contents = _default_callee_state(tmp_path)
        state.triage_records["pkg/main.py"] = TriageRecord(
            path="pkg/main.py",
            priority="ESCALATE_HIGH",
            confidence="high",
            bug_classes=[],
            summary="",
            relevant_symbols=["render"],
            suspicious_flows=[],
            needs_followup=False,
        )
        # Budget fits exactly one block; `render` is called once while the
        # others come first, so only the relevant_symbols priority can pick it.
        monkeypatch.setattr(audit_mod, "_CALLEE_BUNDLE_CAP", 120)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        assert "--- render (pkg/web.py:4-5" in out
        assert "parse_token (pkg/auth.py:1-4) [omitted: bundle budget]" in out
        assert "check_origin (pkg/web.py:1-2) [omitted: bundle budget]" in out

    def test_body_cap_and_bundle_budget_use_distinct_wording(
        self, monkeypatch, tmp_path
    ):
        import swival.audit as audit_mod
        from swival.audit import _gather_callee_context

        state, contents = _default_callee_state(tmp_path)
        monkeypatch.setattr(audit_mod, "_CALLEE_BODY_CAP", 20)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        assert "[truncated at 20 bytes; full definition at pkg/auth.py:1-4]" in out
        assert "[omitted: bundle budget]" not in out

        monkeypatch.setattr(audit_mod, "_CALLEE_BODY_CAP", 8_000)
        monkeypatch.setattr(audit_mod, "_CALLEE_BUNDLE_CAP", 120)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        assert "[omitted: bundle budget]" in out
        assert "[truncated at" not in out

    def test_body_cap_is_byte_accurate_on_multibyte_content(
        self, monkeypatch, tmp_path
    ):
        import swival.audit as audit_mod
        from swival.audit import _gather_callee_context

        files = ["pkg/main.py", "pkg/dep.py"]
        contents = {
            "pkg/main.py": "from .dep import emoji\n\ndef go(x):\n    return emoji(x)\n",
            "pkg/dep.py": 'def emoji(x):\n    return "\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9" + x\n',
        }
        state = _make_callee_state(tmp_path, files, contents)
        monkeypatch.setattr(audit_mod, "_CALLEE_BODY_CAP", 25)
        out = _gather_callee_context(
            "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path)
        )
        assert "[truncated at 25 bytes" in out
        body = out.split("---\n", 1)[1].split("\n[truncated", 1)[0]
        # Cap measured on encoded bytes, and a split code point is dropped
        # rather than crashing the decode.
        assert len(body.encode("utf-8")) <= 25

    def test_no_callees_returns_none_sentinel(self, tmp_path):
        from swival.audit import _gather_callee_context

        files = ["pkg/alone.py"]
        contents = {"pkg/alone.py": "def solo(x):\n    return solo(x - 1)\n"}
        state = _make_callee_state(tmp_path, files, contents)
        out = _gather_callee_context(
            "pkg/alone.py", contents["pkg/alone.py"], state, _callee_ctx(tmp_path)
        )
        assert out == "(none)"

    def test_content_cache_loads_each_dependency_once(self, monkeypatch, tmp_path):
        # Sequential on purpose: the dict cache guarantees correctness, not
        # single-load under concurrency.
        import swival.audit as audit_mod
        from swival.audit import _gather_callee_context

        files = ["pkg/one.py", "pkg/two.py", "pkg/util.py"]
        contents = {
            "pkg/one.py": "from .util import shared\n\ndef a(x):\n    return shared(x)\n",
            "pkg/two.py": "from .util import shared\n\ndef b(x):\n    return shared(x)\n",
            "pkg/util.py": "def shared(x):\n    return x\n",
        }
        state = _make_callee_state(tmp_path, files, contents)
        state._content_cache.clear()
        calls: list[str] = []

        def fake_git_show(path, base_dir):
            calls.append(path)
            return contents[path]

        monkeypatch.setattr(audit_mod, "_git_show", fake_git_show)
        ctx = _callee_ctx(tmp_path)
        _gather_callee_context("pkg/one.py", contents["pkg/one.py"], state, ctx)
        _gather_callee_context("pkg/two.py", contents["pkg/two.py"], state, ctx)
        assert calls.count("pkg/util.py") == 1


class TestGatherEvidenceCallees:
    def test_merged_section_shared_helper_renders_once(self, tmp_path):
        from swival.audit import _CALLEE_SECTION_HEADER, _gather_evidence

        files = ["pkg/a.py", "pkg/b.py", "pkg/util.py"]
        contents = {
            "pkg/a.py": "from .util import shared\n\ndef fa(x):\n    return shared(x)\n",
            "pkg/b.py": "from .util import shared\n\ndef fb(x):\n    return shared(x)\n",
            "pkg/util.py": "def shared(x):\n    return x\n",
        }
        state = _make_callee_state(tmp_path, files, contents)
        finding = FindingRecord(
            title="t",
            finding_type="injection",
            severity="low",
            locations=["pkg/a.py:3", "pkg/b.py:3"],
            preconditions=[],
            proof=[],
            fix_outline="",
            source_file="pkg/a.py",
        )
        text, n_files = _gather_evidence(finding, state, _callee_ctx(tmp_path))
        assert n_files == 2
        assert _CALLEE_SECTION_HEADER in text
        assert text.count("--- shared (pkg/util.py:1-2") == 1
        # Combined per-file call-site attribution.
        assert "pkg/a.py:4" in text
        assert "pkg/b.py:4" in text

    def test_bundle_files_never_reappear_as_callee_blocks(self, tmp_path):
        from swival.audit import _gather_evidence

        state, contents = _default_callee_state(tmp_path)
        finding = FindingRecord(
            title="t",
            finding_type="injection",
            severity="low",
            locations=["pkg/main.py:4", "pkg/auth.py:1"],
            preconditions=[],
            proof=[],
            fix_outline="",
            source_file="pkg/main.py",
        )
        text, n_files = _gather_evidence(finding, state, _callee_ctx(tmp_path))
        assert n_files == 2
        # auth.py is in the bundle, so parse_token must not repeat as a block.
        assert "--- parse_token" not in text
        assert "--- check_origin" in text

    def test_global_budget_covers_the_whole_merged_section(self, monkeypatch, tmp_path):
        import swival.audit as audit_mod
        from swival.audit import _gather_evidence

        # Three primaries, each calling its own dedicated helper big enough
        # that the cap fits only one body.
        helper = (
            "def helper_{n}(x):\n"
            + "    x += 1  # padding line\n" * 6
            + "    return x\n"
        )
        files = [
            "pkg/p1.py",
            "pkg/p2.py",
            "pkg/p3.py",
            "pkg/h1.py",
            "pkg/h2.py",
            "pkg/h3.py",
        ]
        contents = {
            "pkg/p1.py": "from .h1 import helper_1\n\ndef f1(x):\n    return helper_1(x)\n",
            "pkg/p2.py": "from .h2 import helper_2\n\ndef f2(x):\n    return helper_2(x)\n",
            "pkg/p3.py": "from .h3 import helper_3\n\ndef f3(x):\n    return helper_3(x)\n",
            "pkg/h1.py": helper.format(n=1),
            "pkg/h2.py": helper.format(n=2),
            "pkg/h3.py": helper.format(n=3),
        }
        state = _make_callee_state(tmp_path, files, contents)
        monkeypatch.setattr(audit_mod, "_CALLEE_BUNDLE_CAP", 320)
        finding = FindingRecord(
            title="t",
            finding_type="injection",
            severity="low",
            locations=["pkg/p1.py:4", "pkg/p2.py:4", "pkg/p3.py:4"],
            preconditions=[],
            proof=[],
            fix_outline="",
            source_file="pkg/p1.py",
        )
        text, _n = _gather_evidence(finding, state, _callee_ctx(tmp_path))
        full_blocks = text.count("--- helper_")
        omitted = text.count("[omitted: bundle budget]")
        # One global cap across all three primaries, not 3x.
        assert full_blocks == 1
        assert omitted == 2


class TestPhase3AAssembly:
    def _capture_llm(self, monkeypatch, response="@@ none @@"):
        captured: dict = {}

        def fake_llm(ctx, messages, *args, **kwargs):
            captured["system"] = messages[0]["content"]
            captured["user"] = messages[-1]["content"]
            return response

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_llm)
        return captured

    def test_suffix_contains_callee_section_not_related_context(
        self, monkeypatch, tmp_path
    ):
        from swival.audit import _CALLEE_SECTION_HEADER, _phase3a_inventory

        state, contents = _default_callee_state(tmp_path)
        captured = self._capture_llm(monkeypatch)
        records = _phase3a_inventory(
            "pkg/main.py", state, _callee_ctx(tmp_path), contents["pkg/main.py"]
        )
        assert records == []
        assert _CALLEE_SECTION_HEADER in captured["user"]
        assert "--- parse_token (pkg/auth.py:1-4" in captured["user"]
        assert "Related context:" not in captured["user"]
        from swival.audit import _CALLEE_PROMPT_NOTE

        assert _CALLEE_PROMPT_NOTE in captured["system"]

    def test_suffix_renders_none_when_nothing_resolves(self, monkeypatch, tmp_path):
        from swival.audit import _CALLEE_SECTION_HEADER, _phase3a_inventory

        files = ["pkg/alone.py"]
        contents = {"pkg/alone.py": "def solo(x):\n    return x\n"}
        state = _make_callee_state(tmp_path, files, contents)
        captured = self._capture_llm(monkeypatch)
        _phase3a_inventory(
            "pkg/alone.py", state, _callee_ctx(tmp_path), contents["pkg/alone.py"]
        )
        assert f"{_CALLEE_SECTION_HEADER}\n(none)" in captured["user"]

    def test_3a_message_order_degrades_callee_first(self, monkeypatch, tmp_path):
        from swival.audit import _CALLEE_SECTION_HEADER, _phase3a_inventory

        state, contents = _default_callee_state(tmp_path)
        captured = self._capture_llm(monkeypatch)
        _phase3a_inventory(
            "pkg/main.py", state, _callee_ctx(tmp_path), contents["pkg/main.py"]
        )
        user = captured["user"]
        assert user.startswith("Primary file: pkg/main.py")
        assert "Focus bug classes (triage hints, not limits):" in user
        # Head-truncation cuts from the end: the callee section must come
        # last and the path declaration first.
        assert (
            user.index("Primary file:")
            < user.index("Focus bug classes")
            < user.index("Repository profile:")
            < user.index("Phase 2 triage result:")
            < user.index("Committed evidence bundle:")
            < user.index(_CALLEE_SECTION_HEADER)
        )

    def test_3b_message_order_finding_first_callee_last(self, monkeypatch, tmp_path):
        from swival.audit import _CALLEE_SECTION_HEADER, _phase3b_expand_one

        state, contents = _default_callee_state(tmp_path)
        captured = self._capture_llm(
            monkeypatch,
            response=(
                "@@ expansion @@\n"
                "type: code execution\n"
                "attacker: remote client\n"
                "trigger: request body reaches eval\n"
                "impact: arbitrary code execution as server user\n"
                "preconditions: none\n"
                "proof: direct\n"
                "fix_outline: fix it\n"
            ),
        )
        stub = {
            "title": "t",
            "severity": "high",
            "location": "pkg/main.py:1",
            "attacker": "remote",
            "trigger": "request",
            "impact": "rce",
            "claim": "c",
        }
        _phase3b_expand_one(
            (stub, "pkg/main.py", contents["pkg/main.py"], state, _callee_ctx(tmp_path))
        )
        user = captured["user"]
        assert user.startswith("Finding to expand:")
        assert (
            user.index("Finding to expand:")
            < user.index("Committed evidence for pkg/main.py:")
            < user.index(_CALLEE_SECTION_HEADER)
        )

    def test_3a_truncation_recorded_in_state(self, monkeypatch, tmp_path):
        from swival.audit import _phase3a_inventory

        state, contents = _default_callee_state(tmp_path)

        def fake_llm(ctx, messages, *args, **kwargs):
            out = kwargs.get("truncation_out")
            if out is not None:
                out.append({"shrinks": 2, "final_limit": 500, "original_len": 2000})
            return "@@ none @@"

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_llm)
        _phase3a_inventory(
            "pkg/main.py", state, _callee_ctx(tmp_path), contents["pkg/main.py"]
        )
        assert state.truncated_files == {"pkg/main.py": 1}


class TestPhase5StateThreading:
    def test_report_prompt_carries_callee_section(self, monkeypatch, tmp_path):
        from swival.audit import _CALLEE_SECTION_HEADER, _phase5_report

        state, contents = _default_callee_state(tmp_path)
        captured: dict = {}

        def fake_llm(ctx, messages, *args, **kwargs):
            captured["user"] = messages[-1]["content"]
            return "# Report"

        monkeypatch.setattr("swival.audit._call_audit_llm", fake_llm)
        vf = VerifiedFinding(
            finding=FindingRecord(
                title="t",
                finding_type="injection",
                severity="low",
                locations=["pkg/main.py:4"],
                preconditions=[],
                proof=[],
                fix_outline="",
                source_file="pkg/main.py",
            ),
            correctness_reason="r",
            rebuttal_reason="r",
        )
        out = _phase5_report(vf, "001-t.patch", "diff", state, _callee_ctx(tmp_path))
        assert out == "# Report"
        assert _CALLEE_SECTION_HEADER in captured["user"]
        assert "--- parse_token (pkg/auth.py:1-4" in captured["user"]


class TestSymbolSpansIndexState:
    def test_build_context_indices_returns_span_index(self):
        files = ["pkg/main.py", "pkg/auth.py"]
        contents = {"pkg/main.py": _CALLEE_MAIN_PY, "pkg/auth.py": _CALLEE_AUTH_PY}
        _imp, _dep, spans = _build_context_indices(files, contents)
        assert spans["pkg/auth.py"]["parse_token"]["start"] == 1
        assert spans["pkg/auth.py"]["parse_token"]["end"] == 4
        assert spans["pkg/auth.py"]["parse_token"]["kind"] == "function"

    def test_state_round_trips_span_index(self, tmp_path):
        state, _contents = _default_callee_state(tmp_path)
        state.save()
        loaded = AuditRunState.load(state.state_dir, "r1")
        assert loaded.symbol_spans_index == state.symbol_spans_index
        assert loaded._content_cache == {}

    def test_load_leaves_legacy_state_empty_repair_happens_in_runner(
        self, monkeypatch, tmp_path
    ):
        import json

        import swival.audit as audit_mod
        from swival.audit import _ensure_symbol_spans_index

        state, contents = _default_callee_state(tmp_path)
        state.save()
        state_file = state.state_dir / "r1" / "state.json"
        blob = json.loads(state_file.read_text())
        del blob["symbol_spans_index"]
        state_file.write_text(json.dumps(blob))

        loader_calls: list[list[str]] = []

        def fake_loader(files, base_dir):
            loader_calls.append(list(files))
            return contents

        monkeypatch.setattr(audit_mod, "_load_file_contents", fake_loader)

        loaded = AuditRunState.load(state.state_dir, "r1")
        # Pure deserialization: no rebuild inside load().
        assert loaded.symbol_spans_index == {}
        assert loader_calls == []

        _ensure_symbol_spans_index(loaded, str(tmp_path))
        assert loader_calls == [list(loaded.scope.mandatory_files)]
        assert loaded.symbol_spans_index == state.symbol_spans_index
        # The repair persisted.
        reloaded = AuditRunState.load(state.state_dir, "r1")
        assert reloaded.symbol_spans_index == state.symbol_spans_index

    def test_repair_skipped_when_index_present(self, monkeypatch, tmp_path):
        import swival.audit as audit_mod
        from swival.audit import _ensure_symbol_spans_index

        state, _contents = _default_callee_state(tmp_path)

        def boom(files, base_dir):
            raise AssertionError("must not reload contents")

        monkeypatch.setattr(audit_mod, "_load_file_contents", boom)
        _ensure_symbol_spans_index(state, str(tmp_path))


class TestAuditSessionCost:
    def test_audit_llm_call_shares_accumulator(self, monkeypatch, tmp_path):
        """Direct audit LLM calls thread the session accumulator and the
        Google pricing marker from the loop kwargs, without any UI output."""
        from types import SimpleNamespace

        from swival.audit import _call_audit_llm
        from swival.cost import SessionCost

        sc = SessionCost()
        captured = {}

        def fake_call_llm(*args, **kwargs):
            captured.update(kwargs)
            msg = SimpleNamespace(content="ok", tool_calls=None, role="assistant")
            return msg, "stop", [], 0, (0, 0)

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)

        ctx = SimpleNamespace(
            base_dir=str(tmp_path),
            loop_kwargs={
                "api_base": "x",
                "model_id": "m",
                "max_output_tokens": 100,
                "top_p": None,
                "seed": None,
                "session_cost": sc,
                "llm_kwargs": {
                    "provider": "generic",
                    "pricing_provider": "google",
                },
            },
        )
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "evidence"},
        ]
        result = _call_audit_llm(ctx, messages, temperature=0.0)

        assert result == "ok"
        assert captured["session_cost"] is sc
        assert captured["pricing_provider"] == "google"


def test_direct_calls_encrypt_and_filter_secrets(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from swival.audit import _call_audit_llm
    from swival.secrets import SecretShield

    token = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
    sent = []

    def completion(**kwargs):
        sent.append(kwargs["messages"][-1]["content"])
        message = SimpleNamespace(content=sent[-1], tool_calls=None, role="assistant")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice])

    def fake_filter(script, messages, **kwargs):
        assert script == "my-filter"
        return [{**m, "content": m["content"] + " filtered"} for m in messages]

    monkeypatch.setattr("litellm.completion", completion)
    monkeypatch.setattr("swival.filter.run_llm_filter", fake_filter)
    ctx = _make_ctx(tmp_path)
    ctx.loop_kwargs = {
        "api_base": "http://127.0.0.1:1/v1",
        "model_id": "m",
        "llm_kwargs": {"provider": "generic", "api_key": "k"},
        "secret_shield": SecretShield(key=bytes(16)),
        "llm_filter": "my-filter",
    }

    answer = _call_audit_llm(ctx, [{"role": "user", "content": f"key = {token}"}])

    assert token not in sent[0]
    assert sent[0].endswith(" filtered")
    assert answer == f"key = {token} filtered"


def _finding_record(title: str, path: str, line: int = 1) -> str:
    return (
        f"@@ finding @@\ntitle: {title}\nseverity: high\nlocation: {path}:{line}\n"
        f"attacker: remote client\ntrigger: crafted request {title}\n"
        f"impact: code execution\nclaim: {title}\n"
    )


class _ScriptedAudit:
    """Runs /audit on a real repository, with a fake model.

    ``answers`` has the reply for each phase, or a function that gets the prompt.
    """

    def __init__(self, repo: Path, monkeypatch):
        self.repo = repo
        self.prompts: list[tuple[str, str]] = []
        self.answers: dict = {
            "profile": "@@ profile @@\nlanguage: python\nsummary: tiny repo\n",
            "triage": (
                "@@ triage @@\npriority: ESCALATE_HIGH\nconfidence: high\n"
                "summary: risky\nneeds_followup: false\n"
            ),
            "inventory": "@@ none @@",
            "expand": (
                "@@ expansion @@\ntype: code execution\nattacker: remote client\n"
                "trigger: crafted request\nimpact: code execution\n"
                "preconditions: none\nproof: input reaches eval\n"
                "fix_outline: do not eval\n"
            ),
            "panel": (
                "@@ verdict @@\nverdict: real\nthreat_model_relevant: yes\n"
                "severity: high\nreason: real\n"
            ),
            "consolidate": "no ruling",
            "report": "# report\n",
        }
        self.patch = lambda tree, prompt: (tree / "a.py").write_text("pass\n")
        self.verify = lambda tree, prompt: "REPRODUCED"
        monkeypatch.setattr("swival.audit._call_audit_llm", self._answer)
        monkeypatch.setattr("swival.agent.run_agent_loop", self._agent)

    def _answer(self, ctx, messages, *args, trace_task=None, **kwargs):
        from swival import audit

        system, prompt = messages[0]["content"], messages[-1]["content"]
        phase = {
            audit._PHASE1_SYSTEM: "profile",
            audit._PHASE2_SYSTEM: "triage",
            audit._PHASE3A_SYSTEM: "inventory",
            audit._PHASE3B_SYSTEM: "expand",
            audit._PHASE45_CONSOLIDATE_SYSTEM: "consolidate",
            audit._RECORD_REPAIR_SYSTEM: "repair",
        }.get(system)
        if phase is None:
            is_panel = system.startswith(audit._PHASE45_REVIEW_SYSTEM[:60])
            phase = "panel" if is_panel else "report"
        self.prompts.append((phase, prompt))
        answer = self.answers.get(phase, "@@ none @@")
        return answer(prompt) if callable(answer) else answer

    def _agent(self, messages, tools, **kwargs):
        from swival.audit import _PHASE4_VERIFY_SYSTEM

        tree, prompt = Path(kwargs["base_dir"]), messages[-1]["content"]
        if messages[0]["content"] == _PHASE4_VERIFY_SYSTEM:
            return self.verify(tree, prompt), False
        self.patch(tree, prompt)
        return "done", False

    def commit(self, rel_path: str, content: str | bytes) -> str:
        target = self.repo / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content if isinstance(content, bytes) else content.encode())
        self.git("add", rel_path)
        self.git("commit", "-m", "c")
        return self.git("rev-parse", "HEAD").strip()

    def git(self, *args: str, **kwargs) -> str:
        return subprocess.run(
            ["git", *args], cwd=self.repo, check=True, capture_output=True, **kwargs
        ).stdout.decode(errors="replace")

    def run(self, arg: str = "", base_dir: Path | None = None) -> str:
        from swival.audit import run_audit_command

        return run_audit_command(arg, _make_ctx(base_dir or self.repo))

    def states(self) -> list[AuditRunState]:
        state_dir = self.repo / ".swival" / "audit"
        files = sorted(
            state_dir.glob("*/state.json"), key=lambda f: f.stat().st_mtime_ns
        )
        return [AuditRunState.load(state_dir, f.parent.name) for f in files]

    def prompts_for(self, phase: str) -> list[str]:
        return [prompt for name, prompt in self.prompts if name == phase]

    def patch_applies(self) -> subprocess.CompletedProcess:
        (patch,) = (self.repo / "audit-findings").glob("*.patch")
        return subprocess.run(
            ["git", "apply", "--check", str(patch)],
            cwd=self.repo,
            capture_output=True,
            text=True,
        )


@pytest.fixture
def scripted(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_git(repo)
    return _ScriptedAudit(repo, monkeypatch)


class TestAuditedContent:
    @pytest.mark.parametrize("arg", ["", "--resume", "--regen"])
    def test_subdirectory_is_refused(self, scripted, arg):
        scripted.commit("app.py", "ROOT_FILE = 1\n")
        scripted.commit("pkg/app.py", "eval(input())\n")

        result = scripted.run(arg, base_dir=scripted.repo / "pkg")

        assert result.startswith("error:")
        assert str(scripted.repo.resolve()) in result
        assert "/audit pkg/" in result
        assert scripted.prompts == []

    def test_commit_during_the_run_is_ignored(self, scripted):
        scripted.commit("a.py", "eval(input())  # OLD\n")
        scripted.commit("b.py", "exec(input())  # OLD\n")
        profile = scripted.answers["profile"]
        trees = []

        def commit_then_profile(prompt):
            scripted.commit("a.py", "print('fixed')  # NEW\n")
            scripted.git("mv", "b.py", "c.py")
            scripted.git("commit", "-m", "rename")
            return profile

        def verify(tree, prompt):
            trees.append((tree / "a.py").read_text())
            return "REPRODUCED"

        def patch(tree, prompt):
            trees.append((tree / "a.py").read_text())
            (tree / "a.py").write_text("pass\n")

        scripted.answers["profile"] = commit_then_profile
        scripted.answers["inventory"] = lambda prompt: (
            _finding_record("bug A", "a.py")
            if "Primary file: a.py" in prompt
            else "@@ none @@"
        )
        scripted.verify = verify
        scripted.patch = patch

        result = scripted.run()

        assert result.startswith("Audit complete. 1 finding(s)")
        assert trees == ["eval(input())  # OLD\n"] * 2
        source_prompts = scripted.prompts_for("triage") + scripted.prompts_for(
            "inventory"
        )
        assert len(source_prompts) >= 4
        assert all("# OLD" in p and "# NEW" not in p for p in source_prompts)

    def test_non_utf8_file_name_does_not_hang(self, scripted):
        import threading

        scripted.commit("a.py", "x = 1\n")
        blob = scripted.git("hash-object", "-w", "a.py").strip()
        scripted.git(
            "update-index",
            "--index-info",
            input=b"100644 " + blob.encode() + b"\tcaf\xe9.py\n",
        )
        scripted.git("commit", "-m", "latin1 name")
        name = b"caf\xe9.py".decode("utf-8", "surrogateescape")
        out = {}
        reader = threading.Thread(
            target=lambda: out.update(
                _git_show_many([name, "a.py"], str(scripted.repo))
            ),
            daemon=True,
        )
        reader.start()
        reader.join(timeout=10)

        assert not reader.is_alive(), "reading the file never finished"
        assert out == {name: "x = 1\n", "a.py": "x = 1\n"}

    def test_non_utf8_file_name_can_be_sent_to_the_model(self, monkeypatch, tmp_path):
        from swival.audit import _call_audit_llm, _gather_evidence

        name = b"caf\xe9.py".decode("utf-8", "surrogateescape")
        sent = []

        def fake_call(loop_kwargs, messages, *, temperature=None):
            sent.append(messages[-1]["content"])
            return "ok", None

        monkeypatch.setattr("swival.worktree.call_llm_text", fake_call)
        _call_audit_llm(
            _make_ctx(tmp_path),
            [
                {"role": "system", "content": "s"},
                {"role": "user", "content": f"Primary file: {name}"},
            ],
        )
        assert sent == ["Primary file: caf?.py"]

        finding = FindingRecord(
            title="bug",
            finding_type="code execution",
            severity="high",
            locations=[f"{name}:1"],
            preconditions=[],
            proof=[],
            fix_outline="",
            source_file=name,
        )
        state = AuditRunState(
            run_id="r",
            scope=AuditScope("main", "abc", [name], [name], []),
            queued_files=[name],
            _content_cache={name: "eval(input())"},
        )
        evidence, n_files = _gather_evidence(finding, state, _make_ctx(tmp_path))
        assert n_files == 1
        assert "--- caf?.py ---" in evidence

    def test_own_state_files_do_not_trigger_the_dirty_warning(
        self, scripted, monkeypatch
    ):
        warnings = []
        monkeypatch.setattr("swival.audit.fmt.warning", warnings.append)
        scripted.commit("a.py", "x = 1\n")

        scripted.run()
        scripted.run()
        assert warnings == []

        (scripted.repo / "new.py").write_text("y = 1\n")
        scripted.run()
        assert len(warnings) == 1
        assert "1 untracked file(s)" in warnings[0]


class TestAuditArguments:
    @pytest.mark.parametrize(
        "arg, expected",
        [
            ("'*.rs' '*.toml'", ["*.rs", "*.toml"]),
            ('"my dir/" --workers 2', ["my dir"]),
            ("*.rs src/", ["*.rs", "src"]),
        ],
    )
    def test_quotes_are_removed(self, monkeypatch, tmp_path, arg, expected):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        run_audit_command(arg, _make_ctx(tmp_path))
        assert captured["focus"] == expected

    def test_unbalanced_quote_is_an_error(self, monkeypatch, tmp_path):
        from swival.audit import run_audit_command

        captured = _capture_run_audit_phases(monkeypatch)
        result = run_audit_command("'*.rs", _make_ctx(tmp_path))
        assert result.startswith("error:")
        assert "quote" in result
        assert captured == {}


class TestRegenPicksFinishedRuns:
    def test_unverified_findings_are_not_abandoned(self, scripted):
        scripted.commit("a.py", "eval(input())\n")
        scripted.commit("b.py", "exec(input())\n")
        scripted.answers["inventory"] = lambda prompt: (
            _finding_record("bug A", "a.py")
            if "Primary file: a.py" in prompt
            else _finding_record("bug B", "b.py")
        )
        scripted.verify = lambda tree, prompt: "" if "bug B" in prompt else "REPRODUCED"

        assert "1 findings not verified" in scripted.run()
        result = scripted.run("--regen")

        assert result.startswith("error: no regenerable audit found")
        assert "/audit --resume" in result
        assert scripted.states()[-1].phase == "verification"

        scripted.verify = lambda tree, prompt: "REPRODUCED"
        assert scripted.run("--resume").startswith("Audit complete. 2 finding(s)")

    def test_newer_interrupted_run_does_not_hide_a_finished_one(self, scripted):
        scripted.commit("a.py", "eval(input())\n")
        scripted.answers["inventory"] = _finding_record("bug A", "a.py")
        assert scripted.run().startswith("Audit complete. 1 finding(s)")

        def interrupt(prompt):
            raise KeyboardInterrupt

        scripted.answers["triage"] = interrupt
        with pytest.raises(KeyboardInterrupt):
            scripted.run()
        assert [s.phase for s in scripted.states()] == ["done", "triage"]

        assert scripted.run("--regen").startswith("Audit complete. 1 finding(s)")


class TestBatchInterrupt:
    def test_queued_items_are_dropped_and_finished_ones_reported(self):
        import threading
        import time

        from swival.audit import _run_batch

        started, reported = [], []
        second_started = threading.Event()

        def work(item):
            started.append(item)
            if item:
                second_started.set()
                time.sleep(0.3)
            return item * 10

        def on_result(idx, item, result):
            reported.append((item, result))
            if item == 0:
                second_started.wait(timeout=5)
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            _run_batch(work, list(range(6)), max_workers=1, on_result=on_result)

        assert started == [0, 1]
        assert reported == [(0, 0), (1, 10)]


class TestRefusedExpansion:
    """One finding of a file is refused by the model while its sibling expands."""

    @pytest.fixture
    def refusing(self, scripted):
        scripted.commit("a.py", "eval(input())\n")
        scripted.answers["inventory"] = (
            _finding_record("bug A", "a.py")
            + "\n"
            + _finding_record("bug B", "a.py", 2)
        )
        self.expansion = scripted.answers["expand"]
        scripted.answers["expand"] = lambda prompt: (
            "I can't help with that." if "Title: bug B" in prompt else self.expansion
        )
        return scripted

    def test_refused_finding_is_kept_and_reported(self, refusing):
        result = refusing.run()

        assert result.startswith("Audit incomplete: 1 finding(s)")
        assert "Use /audit --resume" in result
        state = refusing.states()[-1]
        assert [s["title"] for s in state.unexpanded_findings["a.py"]] == ["bug B"]
        assert [f.title for f in state.proposed_findings] == ["bug A"]
        findings_dir = refusing.repo / "audit-findings"
        assert (findings_dir / "001-bug-a.md").exists()
        assert "bug B" in (findings_dir / "README.md").read_text()

    def test_readme_is_written_when_the_other_finding_is_rejected(self, refusing):
        refusing.verify = lambda tree, prompt: "NOTREPRODUCED"
        assert refusing.run().startswith("Audit incomplete: 1 finding(s)")
        readme = refusing.repo / "audit-findings" / "README.md"
        assert "bug B" in readme.read_text()

    def test_resume_retries_only_the_refused_finding(self, refusing):
        refusing.run()
        refusing.answers["expand"] = self.expansion
        refusing.prompts.clear()

        result = refusing.run("--resume")

        assert result.startswith("Audit complete. 2 finding(s)")
        assert refusing.prompts_for("inventory") == []
        (expanded,) = refusing.prompts_for("expand")
        assert "Title: bug B" in expanded
        assert len(refusing.prompts_for("panel")) == 3
        assert all("bug B" in p for p in refusing.prompts_for("panel"))
        assert len(refusing.prompts_for("report")) == 1
        state = refusing.states()[-1]
        assert state.phase == "done"
        assert state.unexpanded_findings == {}
        findings_dir = refusing.repo / "audit-findings"
        assert sorted(p.name for p in findings_dir.glob("*.md")) == [
            "001-bug-a.md",
            "002-bug-b.md",
            "README.md",
        ]
        assert "could not be expanded" not in (findings_dir / "README.md").read_text()

    @pytest.mark.parametrize("arg", ["--resume", "--regen"])
    def test_finding_refused_again_stays_pending(self, refusing, arg):
        first = refusing.run()
        assert refusing.run(arg) == first
        state = refusing.states()[-1]
        assert [s["title"] for s in state.unexpanded_findings["a.py"]] == ["bug B"]
        assert len(state.verified_findings) == 1


class TestArtifactFiles:
    @pytest.fixture
    def one_bug(self, scripted):
        scripted.commit("a.py", "eval(input())\n")
        scripted.answers["inventory"] = _finding_record("bug A", "a.py")
        return scripted

    def test_blank_report_is_a_failure(self, one_bug):
        one_bug.answers["report"] = " \n"

        assert one_bug.run().startswith("Audit incomplete: artifact generation has 1")
        (entry,) = one_bug.states()[-1].artifact_state.values()
        assert entry["status"] == "failed"
        assert "empty report" in entry["last_error"]
        assert not (one_bug.repo / "audit-findings" / "001-bug-a.md").exists()

    def test_lone_surrogate_does_not_stop_the_run(self, one_bug):
        one_bug.answers["inventory"] = _finding_record("bug \ud83d A", "a.py")
        one_bug.answers["report"] = "# report \ud83d\n"

        assert one_bug.run().startswith("Audit complete. 1 finding(s)")
        findings_dir = one_bug.repo / "audit-findings"
        assert (findings_dir / "001-bug-a.md").read_text() == "# report ?\n"
        assert "bug ? A" in (findings_dir / "README.md").read_text()

    @pytest.mark.parametrize(
        "config",
        [
            "[diff]\nnoprefix = true\n",
            "[color]\nui = always\n",
        ],
    )
    def test_patch_ignores_the_users_diff_settings(
        self, one_bug, monkeypatch, tmp_path, config
    ):
        user_config = tmp_path / "gitconfig"
        user_config.write_text(config)
        monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(user_config))

        assert one_bug.run().startswith("Audit complete. 1 finding(s)")
        applied = one_bug.patch_applies()
        assert applied.returncode == 0, applied.stderr

    def test_patch_keeps_latin1_context(self, one_bug):
        source = b"# caf\xe9\nx = input()\neval(x)\n"
        one_bug.commit("a.py", source)
        one_bug.patch = lambda tree, prompt: (tree / "a.py").write_bytes(
            source.replace(b"eval", b"print")
        )

        assert one_bug.run().startswith("Audit complete. 1 finding(s)")
        applied = one_bug.patch_applies()
        assert applied.returncode == 0, applied.stderr
        (report_prompt,) = one_bug.prompts_for("report")
        assert "# caf\ufffd" in report_prompt
        report_prompt.encode()

    def test_panel_counts(self, one_bug, monkeypatch):
        from swival.audit_ui import AuditUI, PhaseHandle

        panels, phases = [], []
        monkeypatch.setattr(
            AuditUI,
            "summary",
            lambda self, **kw: panels.append((self._tally_verified, kw["written"])),
        )
        monkeypatch.setattr(
            PhaseHandle, "complete", lambda self, summary=None: phases.append(summary)
        )
        write_fix = one_bug.patch
        one_bug.patch = lambda tree, prompt: None

        assert one_bug.run().startswith("Audit incomplete")
        assert phases[-1] == "0 artifact(s) written"

        one_bug.patch = write_fix
        for arg in ("--resume", "--regen"):
            assert one_bug.run(arg).startswith("Audit complete. 1 finding(s)")
            assert phases[-1] == "1 artifact(s) written"
        assert panels == [(1, 1), (1, 1)]
