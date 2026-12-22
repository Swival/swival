"""Tests for skills.py — skill discovery, activation, and safe_resolve integration."""

import pytest

from pathlib import Path
from swival.skills import (
    SkillInfo,
    parse_frontmatter,
    validate_skill_name,
    discover_skills,
    activate_skill,
    format_skill_catalog,
    extract_skill_mentions,
    inject_skill_mentions,
    strip_markdown_comments,
    MAX_SKILL_BODY_CHARS,
    MAX_SKILL_NAME_CHARS,
)
from swival.tools import safe_resolve, _read_file, dispatch


def _make_skill(
    parent: Path,
    name: str,
    description: str = "A test skill.",
    body: str = "# Instructions\nDo stuff.",
):
    """Create a skill directory with a SKILL.md file."""
    skill_dir = parent / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    content = f"---\nname: {name}\ndescription: {description}\n---\n\n{body}"
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
    return skill_dir


def _make_skill_with_metaskill(
    parent: Path, name: str, description: str = "A test metaskill."
):
    """Create a skill with a SKILL.star so discover_skills sets metaskill_path."""
    skill_dir = _make_skill(parent, name, description)
    (skill_dir / "SKILL.star").write_text(
        'def run(input):\n    return "ok"', encoding="utf-8"
    )
    return skill_dir


# =========================================================================
# Frontmatter parsing
# =========================================================================


class TestParseFrontmatter:
    def test_valid_plain_scalars(self):
        text = "---\nname: my-skill\ndescription: A simple skill.\n---\n\n# Body"
        result = parse_frontmatter(text)
        assert isinstance(result, dict)
        assert result["name"] == "my-skill"
        assert result["description"] == "A simple skill."
        assert result["body"] == "# Body"

    def test_valid_double_quoted(self):
        text = '---\nname: "my-skill"\ndescription: "Deploy to https://example.com"\n---\n\nBody'
        result = parse_frontmatter(text)
        assert result["name"] == "my-skill"
        assert result["description"] == "Deploy to https://example.com"

    def test_valid_single_quoted(self):
        text = "---\nname: 'my-skill'\ndescription: 'A skill with \\'quotes\\''\n---\n\nBody"
        result = parse_frontmatter(text)
        assert result["name"] == "my-skill"
        assert result["description"] == "A skill with 'quotes'"

    def test_missing_closing_quote(self):
        text = '---\nname: "my-skill\ndescription: A skill.\n---\n\nBody'
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "closing" in result

    def test_trailing_garbage_after_quote(self):
        text = '---\nname: "my-skill" extra\ndescription: A skill.\n---\n\nBody'
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "trailing" in result

    def test_multiline_folded(self):
        text = "---\nname: my-skill\ndescription: This is a long\n  description that spans\n  multiple lines.\n---\n\nBody"
        result = parse_frontmatter(text)
        assert (
            result["description"]
            == "This is a long description that spans multiple lines."
        )

    def test_multiline_literal(self):
        text = (
            "---\nname: my-skill\ndescription: |\n  Line one.\n  Line two.\n---\n\nBody"
        )
        result = parse_frontmatter(text)
        assert result["description"] == "Line one.\nLine two."

    @pytest.mark.parametrize(
        "style, expected",
        [("|", "First\nline.\n\nSecond."), (">", "First line. Second.")],
    )
    def test_block_with_blank_line(self, style, expected):
        text = (
            f"---\nname: |\n  my-skill\n\ndescription: {style}\n"
            "  First\n  line.\n\n  Second.\n\n---\n\nBody"
        )
        result = parse_frontmatter(text)
        assert result["name"] == "my-skill"
        assert result["description"] == expected

    def test_missing_opening_delimiter(self):
        text = "name: my-skill\ndescription: A skill.\n---\n\nBody"
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "opening" in result

    def test_missing_closing_delimiter(self):
        text = "---\nname: my-skill\ndescription: A skill.\n\nBody without closing"
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "closing" in result

    def test_missing_name(self):
        text = "---\ndescription: A skill.\n---\n\nBody"
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "name" in result

    def test_missing_description(self):
        text = "---\nname: my-skill\n---\n\nBody"
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "description" in result

    def test_empty_name(self):
        text = "---\nname:\ndescription: A skill.\n---\n\nBody"
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "empty" in result

    def test_empty_description(self):
        text = "---\nname: my-skill\ndescription:\n---\n\nBody"
        result = parse_frontmatter(text)
        assert isinstance(result, str)
        assert "empty" in result

    def test_unknown_fields_skipped(self):
        text = "---\nname: my-skill\nmetadata: ignore-me\n  nested: also-ignored\ndescription: A skill.\nlicense: MIT\n---\n\nBody"
        result = parse_frontmatter(text)
        assert isinstance(result, dict)
        assert result["name"] == "my-skill"
        assert result["description"] == "A skill."
        assert "metadata" not in result
        assert "license" not in result

    def test_colon_in_description_value(self):
        text = '---\nname: my-skill\ndescription: "Deploy to https://example.com:8080/path"\n---\n\nBody'
        result = parse_frontmatter(text)
        assert result["description"] == "Deploy to https://example.com:8080/path"

    def test_empty_body(self):
        text = "---\nname: my-skill\ndescription: A skill.\n---\n"
        result = parse_frontmatter(text)
        assert isinstance(result, dict)
        assert result["body"] == ""


# =========================================================================
# Name validation
# =========================================================================


class TestValidateSkillName:
    def test_valid_simple(self):
        assert validate_skill_name("pdf", "pdf") is None

    def test_valid_hyphenated(self):
        assert validate_skill_name("code-review", "code-review") is None

    def test_valid_single_char(self):
        assert validate_skill_name("a", "a") is None

    def test_valid_max_length(self):
        name = "a" * MAX_SKILL_NAME_CHARS
        assert validate_skill_name(name, name) is None

    def test_invalid_uppercase(self):
        err = validate_skill_name("PDF", "PDF")
        assert err is not None
        assert "lowercase" in err

    def test_invalid_leading_hyphen(self):
        err = validate_skill_name("-pdf", "-pdf")
        assert err is not None

    def test_invalid_trailing_hyphen(self):
        err = validate_skill_name("pdf-", "pdf-")
        assert err is not None

    def test_invalid_consecutive_hyphens(self):
        err = validate_skill_name("pdf--review", "pdf--review")
        assert err is not None
        assert "consecutive" in err

    def test_invalid_too_long(self):
        name = "a" * (MAX_SKILL_NAME_CHARS + 1)
        err = validate_skill_name(name, name)
        assert err is not None
        assert "exceeds" in err

    def test_invalid_underscore(self):
        err = validate_skill_name("pdf_review", "pdf_review")
        assert err is not None

    def test_invalid_dot(self):
        err = validate_skill_name("pdf.review", "pdf.review")
        assert err is not None

    def test_invalid_empty(self):
        err = validate_skill_name("", "")
        assert err is not None

    def test_directory_mismatch(self):
        err = validate_skill_name("pdf", "pdf-tool")
        assert err is not None
        assert "does not match" in err


# =========================================================================
# Discovery
# =========================================================================


class TestDiscoverSkills:
    def test_no_skills_dir(self, tmp_path):
        """No .swival/skills/ directory — empty catalog, no error."""
        catalog = discover_skills(str(tmp_path))
        assert catalog == {}

    def test_empty_skills_dir(self, tmp_path):
        (tmp_path / ".swival" / "skills").mkdir(parents=True)
        catalog = discover_skills(str(tmp_path))
        assert catalog == {}

    def test_valid_skills_found(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "pdf", "Extract text from PDFs.")
        _make_skill(skills_dir, "deploy", "Deploy the application.")

        catalog = discover_skills(str(tmp_path))
        assert len(catalog) == 2
        assert "pdf" in catalog
        assert "deploy" in catalog
        assert catalog["pdf"].description == "Extract text from PDFs."
        assert catalog["pdf"].is_local is True

    def test_invalid_skills_skipped(self, tmp_path, capsys):
        skills_dir = tmp_path / ".swival" / "skills"
        # Invalid: name mismatch
        skill_dir = skills_dir / "wrong-name"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: different\ndescription: Bad.\n---\n\nBody"
        )

        catalog = discover_skills(str(tmp_path), verbose=True)
        assert catalog == {}
        captured = capsys.readouterr()
        assert "Warning:" in captured.err

    def test_extra_skills_dir(self, tmp_path):
        # Use a separate directory outside base_dir for external skills
        import tempfile

        with tempfile.TemporaryDirectory() as ext_tmp:
            extra = Path(ext_tmp) / "global-skills"
            _make_skill(extra, "lint", "Lint code.")

            catalog = discover_skills(str(tmp_path), extra_dirs=[str(extra)])
            assert "lint" in catalog
            assert catalog["lint"].is_local is False

    def test_project_local_beats_extra(self, tmp_path, capsys):
        local_skills = tmp_path / ".swival" / "skills"
        _make_skill(local_skills, "pdf", "Local PDF skill.")

        extra = tmp_path / "global-skills"
        _make_skill(extra, "pdf", "Global PDF skill.")

        catalog = discover_skills(str(tmp_path), extra_dirs=[str(extra)], verbose=True)
        assert len(catalog) == 1
        assert catalog["pdf"].description == "Local PDF skill."
        captured = capsys.readouterr()
        assert "ignored; already loaded" in " ".join(captured.err.split())

    def test_first_extra_dir_wins(self, tmp_path, capsys):
        extra1 = tmp_path / "extra1"
        _make_skill(extra1, "lint", "First lint.")
        extra2 = tmp_path / "extra2"
        _make_skill(extra2, "lint", "Second lint.")

        catalog = discover_skills(
            str(tmp_path), extra_dirs=[str(extra1), str(extra2)], verbose=True
        )
        assert catalog["lint"].description == "First lint."
        captured = capsys.readouterr()
        assert "ignored; already loaded" in " ".join(captured.err.split())

    def test_nonexistent_extra_dir(self, tmp_path, capsys):
        catalog = discover_skills(
            str(tmp_path), extra_dirs=["/nonexistent/path"], verbose=True
        )
        assert catalog == {}
        captured = capsys.readouterr()
        assert "does not exist" in captured.err

    def test_extra_dir_is_file(self, tmp_path, capsys):
        f = tmp_path / "not-a-dir"
        f.write_text("oops")
        catalog = discover_skills(str(tmp_path), extra_dirs=[str(f)], verbose=True)
        assert catalog == {}
        captured = capsys.readouterr()
        assert "not a directory" in captured.err

    def test_non_utf8_skill_md_skipped(self, tmp_path, capsys):
        """A SKILL.md with invalid UTF-8 should be skipped, not crash."""
        skills_dir = tmp_path / ".swival" / "skills"
        skill_dir = skills_dir / "bad"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_bytes(
            b"---\nname: bad\ndescription: \xff\xfe broken\n---\n\nBody"
        )

        catalog = discover_skills(str(tmp_path), verbose=True)
        assert "bad" not in catalog
        captured = capsys.readouterr()
        assert "Warning:" in captured.err

    def test_skills_dir_pointing_directly_at_skill(self, tmp_path):
        """--skills-dir can point directly at a directory containing SKILL.md."""
        skill_dir = tmp_path / "some" / "path" / "fastly-cli"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: fastly-cli\ndescription: Manage Fastly services.\n---\n\n# Usage\nRun commands.",
        )

        catalog = discover_skills(str(tmp_path), extra_dirs=[str(skill_dir)])
        assert "fastly-cli" in catalog
        assert catalog["fastly-cli"].description == "Manage Fastly services."
        assert catalog["fastly-cli"].path == skill_dir.resolve()

    def test_skills_dir_direct_and_parent_mixed(self, tmp_path):
        """Can mix direct skill dirs and parent dirs in --skills-dir."""
        import tempfile

        with tempfile.TemporaryDirectory() as ext_tmp:
            # A direct skill dir
            direct = Path(ext_tmp) / "direct-skill"
            direct.mkdir()
            (direct / "SKILL.md").write_text(
                "---\nname: direct-skill\ndescription: Direct.\n---\n\nBody",
            )

            # A parent dir with children
            parent = Path(ext_tmp) / "parent"
            _make_skill(parent, "child-a", "Child A.")
            _make_skill(parent, "child-b", "Child B.")

            catalog = discover_skills(
                str(tmp_path),
                extra_dirs=[str(direct), str(parent)],
            )
            assert "direct-skill" in catalog
            assert "child-a" in catalog
            assert "child-b" in catalog

    def test_skills_dir_nested_structure(self, tmp_path):
        """--skills-dir recurses into subdirectories to find SKILL.md files."""
        # Mimic plugins/<plugin>/skills/<skill>/SKILL.md layout
        plugins = tmp_path / "plugins"
        plugin_a = plugins / "plugin-a" / "skills" / "skill-one"
        plugin_a.mkdir(parents=True)
        (plugin_a / "SKILL.md").write_text(
            "---\nname: skill-one\ndescription: First.\n---\n\nBody",
        )
        plugin_b = plugins / "plugin-b" / "skills" / "skill-two"
        plugin_b.mkdir(parents=True)
        (plugin_b / "SKILL.md").write_text(
            "---\nname: skill-two\ndescription: Second.\n---\n\nBody",
        )

        catalog = discover_skills(str(tmp_path), extra_dirs=[str(plugins)])
        assert "skill-one" in catalog
        assert "skill-two" in catalog

    def test_skills_dir_direct_with_subdirs_ignored(self, tmp_path):
        """When --skills-dir points at a SKILL.md dir, its subdirectories are not scanned."""
        skill_dir = tmp_path / "my-skill"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: my-skill\ndescription: Top-level.\n---\n\nBody",
        )
        # A nested skill that should NOT be discovered
        nested = skill_dir / "nested"
        nested.mkdir()
        (nested / "SKILL.md").write_text(
            "---\nname: nested\ndescription: Nested.\n---\n\nBody",
        )

        catalog = discover_skills(str(tmp_path), extra_dirs=[str(skill_dir)])
        assert "my-skill" in catalog
        assert "nested" not in catalog


# =========================================================================
# .agents/skills/ discovery
# =========================================================================


class TestAgentsSkillsDir:
    def test_discover_from_agents_skills_dir(self, tmp_path):
        """Skills in .agents/skills/ are discovered."""
        agents_skills = tmp_path / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Lint code.")

        catalog = discover_skills(str(tmp_path))
        assert "lint" in catalog
        assert catalog["lint"].description == "Lint code."

    def test_agents_skills_are_local(self, tmp_path):
        """Skills from .agents/skills/ inside the repo are is_local=True."""
        agents_skills = tmp_path / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Lint code.")

        catalog = discover_skills(str(tmp_path))
        assert catalog["lint"].is_local is True

    def test_agents_skills_symlinked_outside(self, tmp_path):
        """.agents symlinked outside repo yields is_local=False."""
        external = tmp_path / "external-skills"
        _make_skill(external, "lint", "Lint code.")

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / ".agents" / "skills").mkdir(parents=True)
        # Symlink the skill dir itself so resolved path is outside repo
        (repo / ".agents" / "skills" / "lint").symlink_to(external / "lint")

        catalog = discover_skills(str(repo))
        assert "lint" in catalog
        assert catalog["lint"].is_local is False

    def test_swival_skills_take_precedence(self, tmp_path, capsys):
        """.swival/skills/ wins over .agents/skills/ for same name."""
        swival_skills = tmp_path / ".swival" / "skills"
        _make_skill(swival_skills, "lint", "Swival lint.")

        agents_skills = tmp_path / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Agents lint.")

        catalog = discover_skills(str(tmp_path), verbose=True)
        assert len(catalog) == 1
        assert catalog["lint"].description == "Swival lint."
        captured = capsys.readouterr()
        assert "ignored; already loaded" in " ".join(captured.err.split())

    def test_both_dirs_combined(self, tmp_path):
        """Different skills from both dirs are all discovered."""
        swival_skills = tmp_path / ".swival" / "skills"
        _make_skill(swival_skills, "deploy", "Deploy app.")

        agents_skills = tmp_path / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Lint code.")

        catalog = discover_skills(str(tmp_path))
        assert len(catalog) == 2
        assert "deploy" in catalog
        assert "lint" in catalog

    def test_agents_skills_dir_missing(self, tmp_path):
        """No error when .agents/skills/ doesn't exist."""
        catalog = discover_skills(str(tmp_path))
        assert catalog == {}

    def test_agents_skills_take_precedence_over_extra(self, tmp_path, capsys):
        """.agents/skills/ wins over --skills-dir for same name."""
        import tempfile

        agents_skills = tmp_path / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Agents lint.")

        with tempfile.TemporaryDirectory() as ext_tmp:
            extra = Path(ext_tmp) / "extra-skills"
            _make_skill(extra, "lint", "Extra lint.")

            catalog = discover_skills(
                str(tmp_path), extra_dirs=[str(extra)], verbose=True
            )
            assert catalog["lint"].description == "Agents lint."
            captured = capsys.readouterr()
            assert "ignored; already loaded" in " ".join(captured.err.split())

    def test_agents_skills_not_rescanned_via_extra_dirs(self, tmp_path, capsys):
        """Passing .agents/skills/ as extra_dirs skips the path, not just dedupes."""
        agents_skills = tmp_path / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Agents lint.")

        catalog = discover_skills(
            str(tmp_path), extra_dirs=[str(agents_skills)], verbose=True
        )
        assert len(catalog) == 1
        assert catalog["lint"].description == "Agents lint."
        captured = capsys.readouterr()
        assert "ignored; already loaded" not in captured.err


# =========================================================================
# Global skills (~/.config/swival/skills/)
# =========================================================================


class TestGlobalSkills:
    """Tests for automatic global skills directory discovery."""

    def _set_global_dirs(self, monkeypatch, *dirs):
        """Override _global_skill_dirs to return the given paths."""
        monkeypatch.setattr("swival.skills._global_skill_dirs", lambda: list(dirs))

    def test_global_skills_discovered(self, tmp_path, monkeypatch):
        """Skills in the global config skills/ dir are discovered."""
        global_skills = tmp_path / "global-config" / "skills"
        _make_skill(global_skills, "my-global", "A global skill.")
        self._set_global_dirs(monkeypatch, global_skills)

        repo = tmp_path / "repo"
        repo.mkdir()
        catalog = discover_skills(str(repo))
        assert "my-global" in catalog
        assert catalog["my-global"].description == "A global skill."

    def test_global_skills_precedence_vs_project(self, tmp_path, monkeypatch, capsys):
        """Project .swival/skills/ wins over global for same name."""
        global_skills = tmp_path / "global-config" / "skills"
        _make_skill(global_skills, "lint", "Global lint.")
        self._set_global_dirs(monkeypatch, global_skills)

        repo = tmp_path / "repo"
        _make_skill(repo / ".swival" / "skills", "lint", "Project lint.")

        catalog = discover_skills(str(repo), verbose=True)
        assert catalog["lint"].description == "Project lint."
        captured = capsys.readouterr()
        assert "ignored; already loaded" in " ".join(captured.err.split())

    def test_global_skills_precedence_vs_agents(self, tmp_path, monkeypatch, capsys):
        """.agents/skills/ wins over global for same name."""
        global_skills = tmp_path / "global-config" / "skills"
        _make_skill(global_skills, "lint", "Global lint.")
        self._set_global_dirs(monkeypatch, global_skills)

        repo = tmp_path / "repo"
        _make_skill(repo / ".agents" / "skills", "lint", "Agents lint.")

        catalog = discover_skills(str(repo), verbose=True)
        assert catalog["lint"].description == "Agents lint."

    def test_global_skills_precedence_vs_skills_dir(
        self, tmp_path, monkeypatch, capsys
    ):
        """Explicit --skills-dir wins over global for same name."""
        global_skills = tmp_path / "global-config" / "skills"
        _make_skill(global_skills, "lint", "Global lint.")
        self._set_global_dirs(monkeypatch, global_skills)

        extra = tmp_path / "extra-skills"
        _make_skill(extra, "lint", "Extra lint.")

        repo = tmp_path / "repo"
        repo.mkdir()
        catalog = discover_skills(str(repo), extra_dirs=[str(extra)], verbose=True)
        assert catalog["lint"].description == "Extra lint."

    def test_global_skills_dir_missing(self, tmp_path, monkeypatch):
        """No error when global dirs don't exist."""
        self._set_global_dirs(monkeypatch, tmp_path / "no-such-dir" / "skills")
        repo = tmp_path / "repo"
        repo.mkdir()
        catalog = discover_skills(str(repo))
        assert catalog == {}

    def test_global_skills_dedup_with_skills_dir(self, tmp_path, monkeypatch, capsys):
        """Same path in both global and --skills-dir is only scanned once."""
        global_skills = tmp_path / "global-config" / "skills"
        _make_skill(global_skills, "lint", "Global lint.")
        self._set_global_dirs(monkeypatch, global_skills)

        repo = tmp_path / "repo"
        repo.mkdir()
        # Pass the same global skills dir as an explicit extra dir
        catalog = discover_skills(
            str(repo),
            extra_dirs=[str(global_skills)],
            verbose=True,
        )
        assert len(catalog) == 1
        assert catalog["lint"].description == "Global lint."
        # Should NOT see "ignored; already loaded" — the scanned set prevents rescanning
        captured = capsys.readouterr()
        assert "ignored; already loaded" not in captured.err

    def test_home_agents_skills_discovered(self, tmp_path, monkeypatch):
        """Skills in ~/.agents/skills/ are discovered."""
        agents_skills = tmp_path / "fakehome" / ".agents" / "skills"
        _make_skill(agents_skills, "shared", "A shared skill.")
        self._set_global_dirs(monkeypatch, agents_skills)

        repo = tmp_path / "repo"
        repo.mkdir()
        catalog = discover_skills(str(repo))
        assert "shared" in catalog
        assert catalog["shared"].description == "A shared skill."

    def test_swival_global_wins_over_home_agents(self, tmp_path, monkeypatch, capsys):
        """~/.config/swival/skills/ wins over ~/.agents/skills/ for same name."""
        swival_skills = tmp_path / "global-config" / "skills"
        _make_skill(swival_skills, "lint", "Swival global lint.")

        agents_skills = tmp_path / "fakehome" / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Home agents lint.")

        # swival global listed first = higher precedence
        self._set_global_dirs(monkeypatch, swival_skills, agents_skills)

        repo = tmp_path / "repo"
        repo.mkdir()
        catalog = discover_skills(str(repo), verbose=True)
        assert catalog["lint"].description == "Swival global lint."

    def test_home_agents_precedence_vs_skills_dir(self, tmp_path, monkeypatch, capsys):
        """Explicit --skills-dir wins over ~/.agents/skills/ for same name."""
        agents_skills = tmp_path / "fakehome" / ".agents" / "skills"
        _make_skill(agents_skills, "lint", "Home agents lint.")
        self._set_global_dirs(monkeypatch, agents_skills)

        extra = tmp_path / "extra-skills"
        _make_skill(extra, "lint", "Extra lint.")

        repo = tmp_path / "repo"
        repo.mkdir()
        catalog = discover_skills(str(repo), extra_dirs=[str(extra)], verbose=True)
        assert catalog["lint"].description == "Extra lint."


# =========================================================================
# Activation (use_skill handler)
# =========================================================================


class TestActivateSkill:
    def test_successful_load(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy.", "# Deployment\n\nStep 1: Build.")
        catalog = discover_skills(str(tmp_path))
        read_roots: list[Path] = []

        result = activate_skill("deploy", catalog, read_roots)
        assert "[Skill: deploy activated]" in result
        assert "<skill-instructions>" in result
        assert "# Deployment" in result
        assert "Step 1: Build." in result
        assert "Skill directory:" in result

    def test_unknown_skill(self):
        result = activate_skill("nonexistent", {}, [])
        assert result.startswith("error:")
        assert "nonexistent" in result

    def test_body_truncation(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        long_body = "x" * (MAX_SKILL_BODY_CHARS + 1000)
        _make_skill(skills_dir, "big", "A big skill.", long_body)
        catalog = discover_skills(str(tmp_path))
        read_roots: list[Path] = []

        result = activate_skill("big", catalog, read_roots)
        assert "truncated" in result

    def test_external_skill_appends_read_root(self, tmp_path):
        import tempfile

        with tempfile.TemporaryDirectory() as ext_tmp:
            extra = Path(ext_tmp) / "global"
            _make_skill(extra, "lint", "Lint code.", "# Lint\nRun linter.")

            catalog = discover_skills(str(tmp_path), extra_dirs=[str(extra)])
            read_roots: list[Path] = []

            activate_skill("lint", catalog, read_roots)
            assert len(read_roots) == 1
            assert read_roots[0] == (extra / "lint").resolve()

    def test_local_skill_no_read_root(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "pdf", "PDF skill.", "# PDF")
        catalog = discover_skills(str(tmp_path))
        read_roots: list[Path] = []

        activate_skill("pdf", catalog, read_roots)
        assert len(read_roots) == 0

    def test_reactivate_no_duplicate(self, tmp_path):
        import tempfile

        with tempfile.TemporaryDirectory() as ext_tmp:
            extra = Path(ext_tmp) / "global"
            _make_skill(extra, "lint", "Lint.", "# Lint")
            catalog = discover_skills(str(tmp_path), extra_dirs=[str(extra)])
            read_roots: list[Path] = []

            activate_skill("lint", catalog, read_roots)
            activate_skill("lint", catalog, read_roots)
            assert len(read_roots) == 1

    def test_activation_lists_supporting_files(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "vcl", "VCL skill.", "# VCL")
        # Add reference files
        refs = skills_dir / "vcl" / "references"
        refs.mkdir()
        (refs / "syntax.md").write_text("# Syntax")
        (refs / "builtins.md").write_text("# Builtins")

        catalog = discover_skills(str(tmp_path))
        result = activate_skill("vcl", catalog, [])
        assert "Supporting files in this skill directory:" in result
        assert "references/syntax.md" in result
        assert "references/builtins.md" in result
        assert "read_file with the absolute paths" in result

    def test_activation_no_listing_when_empty(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "bare", "Bare skill.", "# Bare")

        catalog = discover_skills(str(tmp_path))
        result = activate_skill("bare", catalog, [])
        assert "Supporting files" not in result
        assert "read_file with absolute paths under this directory" in result


# =========================================================================
# safe_resolve with extra_read_roots
# =========================================================================


class TestSafeResolveExtraRoots:
    def test_read_under_skill_root(self, tmp_path):
        skill_root = tmp_path / "ext-skill"
        skill_root.mkdir()
        (skill_root / "helper.py").write_text("print('hi')")

        resolved = safe_resolve(
            str(skill_root / "helper.py"),
            str(tmp_path / "project"),
            extra_read_roots=[skill_root.resolve()],
        )
        assert resolved == (skill_root / "helper.py").resolve()

    def test_traversal_blocked(self, tmp_path):
        skill_root = tmp_path / "ext-skill"
        skill_root.mkdir()
        (tmp_path / "secret.txt").write_text("secret")

        with pytest.raises(ValueError):
            safe_resolve(
                str(skill_root / ".." / "secret.txt"),
                str(tmp_path / "project"),
                extra_read_roots=[skill_root.resolve()],
            )

    def test_symlink_escape_blocked(self, tmp_path):
        skill_root = tmp_path / "ext-skill"
        skill_root.mkdir()
        (tmp_path / "secret.txt").write_text("secret")
        (skill_root / "link").symlink_to(tmp_path / "secret.txt")

        with pytest.raises(ValueError):
            safe_resolve(
                str(skill_root / "link"),
                str(tmp_path / "project"),
                extra_read_roots=[skill_root.resolve()],
            )

    def test_empty_extra_roots_unchanged(self, tmp_path):
        """With no extra roots, behaves like original safe_resolve."""
        (tmp_path / "file.txt").write_text("hello")
        resolved = safe_resolve("file.txt", str(tmp_path), extra_read_roots=[])
        assert resolved == (tmp_path / "file.txt").resolve()

    def test_write_to_skill_root_blocked(self, tmp_path):
        """Write/edit operations don't receive extra_read_roots — they only use base_dir."""
        skill_root = tmp_path / "ext-skill"
        skill_root.mkdir()
        (skill_root / "file.txt").write_text("original")

        # Simulate what write_file does: call safe_resolve without extra_read_roots
        with pytest.raises(ValueError):
            safe_resolve(str(skill_root / "file.txt"), str(tmp_path / "project"))

    def test_multiple_roots(self, tmp_path):
        root1 = tmp_path / "skill-a"
        root1.mkdir()
        (root1 / "a.py").write_text("a")

        root2 = tmp_path / "skill-b"
        root2.mkdir()
        (root2 / "b.py").write_text("b")

        project = tmp_path / "project"
        project.mkdir()

        roots = [root1.resolve(), root2.resolve()]
        assert (
            safe_resolve(str(root1 / "a.py"), str(project), extra_read_roots=roots).name
            == "a.py"
        )
        assert (
            safe_resolve(str(root2 / "b.py"), str(project), extra_read_roots=roots).name
            == "b.py"
        )


# =========================================================================
# read_file with extra_read_roots (via dispatch)
# =========================================================================


class TestReadFileSkillRoots:
    def test_read_file_under_activated_skill_root(self, tmp_path):
        skill_root = tmp_path / "ext-skill"
        skill_root.mkdir()
        (skill_root / "helper.py").write_text("print('hello')\n")

        project = tmp_path / "project"
        project.mkdir()

        result = _read_file(
            str(skill_root / "helper.py"),
            str(project),
            extra_read_roots=[skill_root.resolve()],
        )
        assert "print('hello')" in result

    def test_read_file_via_dispatch(self, tmp_path):
        skill_root = tmp_path / "ext-skill"
        skill_root.mkdir()
        (skill_root / "data.txt").write_text("line1\nline2\n")

        project = tmp_path / "project"
        project.mkdir()

        result = dispatch(
            "read_file",
            {"file_path": str(skill_root / "data.txt")},
            str(project),
            skill_read_roots=[skill_root.resolve()],
        )
        assert "line1" in result
        assert "line2" in result


# =========================================================================
# use_skill via dispatch
# =========================================================================


class TestUseSkillDispatch:
    def test_dispatch_use_skill(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy the app.", "# Deploy\nStep 1.")
        catalog = discover_skills(str(tmp_path))
        read_roots: list[Path] = []

        result = dispatch(
            "use_skill",
            {"name": "deploy"},
            str(tmp_path),
            skills_catalog=catalog,
            skill_read_roots=read_roots,
        )
        assert "[Skill: deploy activated]" in result

    def test_dispatch_use_skill_unknown(self, tmp_path):
        result = dispatch(
            "use_skill",
            {"name": "nope"},
            str(tmp_path),
            skills_catalog={},
            skill_read_roots=[],
        )
        assert result.startswith("error:")


# =========================================================================
# Catalog formatting
# =========================================================================


class TestFormatCatalog:
    def test_empty_catalog(self):
        assert format_skill_catalog({}) == ""

    def test_single_skill(self, tmp_path):
        catalog = {
            "pdf": SkillInfo(
                name="pdf",
                description="Extract text from PDFs.",
                path=tmp_path,
                is_local=True,
            ),
        }
        text = format_skill_catalog(catalog)
        assert "## Skills" in text
        assert "- pdf: Extract text from PDFs." in text
        assert "SKILL.md" in text
        assert "$skill-name" in text
        assert "use_skill" in text

    def test_sorted_output(self, tmp_path):
        catalog = {
            "deploy": SkillInfo(
                name="deploy", description="Deploy.", path=tmp_path, is_local=True
            ),
            "analyze": SkillInfo(
                name="analyze", description="Analyze.", path=tmp_path, is_local=True
            ),
        }
        text = format_skill_catalog(catalog)
        assert text.index("analyze") < text.index("deploy")

    def test_non_local_skill_no_file_path(self, tmp_path):
        """Non-local skills should NOT show a file path in the catalog."""
        catalog = {
            "remote": SkillInfo(
                name="remote",
                description="A remote skill.",
                path=tmp_path,
                is_local=False,
            ),
        }
        text = format_skill_catalog(catalog)
        assert "- remote: A remote skill." in text
        assert str(tmp_path) not in text
        assert (
            "SKILL.md" not in text.split("### Available skills")[1].split("### How")[0]
        )

    def test_local_skill_shows_file_path(self, tmp_path):
        """Local skills should show a file path in the catalog."""
        catalog = {
            "local": SkillInfo(
                name="local",
                description="A local skill.",
                path=tmp_path,
                is_local=True,
            ),
        }
        text = format_skill_catalog(catalog)
        assert f"(file: {tmp_path}/SKILL.md)" in text

    def test_metaskill_tag_suppressed_when_disabled(self, tmp_path):
        """metaskill_names=[] should suppress (metaskill: ...) tag."""
        catalog = {
            "ms": SkillInfo(
                name="ms",
                description="A metaskill.",
                path=tmp_path,
                is_local=True,
                metaskill_path=tmp_path / "SKILL.star",
            )
        }
        text = format_skill_catalog(catalog, metaskill_names=[])
        assert "(metaskill:" not in text
        assert "ms: A metaskill." in text

    def test_metaskill_tag_shown_when_enabled(self, tmp_path):
        catalog = {
            "ms": SkillInfo(
                name="ms",
                description="A metaskill.",
                path=tmp_path,
                is_local=True,
                metaskill_path=tmp_path / "SKILL.star",
            )
        }
        text = format_skill_catalog(catalog, metaskill_names=["ms"])
        assert "(metaskill: starlark)" in text
        assert "### Metaskills" in text

    def test_metaskill_section_absent_when_empty_list(self, tmp_path):
        """Explicitly empty list (policy filtered) should suppress metaskill section."""
        catalog = {
            "ms": SkillInfo(
                name="ms",
                description="A metaskill.",
                path=tmp_path,
                is_local=True,
                metaskill_path=tmp_path / "SKILL.star",
            )
        }
        text = format_skill_catalog(catalog, metaskill_names=[])
        assert "### Metaskills" not in text

    def test_none_infers_from_catalog(self, tmp_path):
        """metaskill_names=None should infer from catalog (backward compat)."""
        catalog = {
            "ms": SkillInfo(
                name="ms",
                description="A metaskill.",
                path=tmp_path,
                is_local=True,
                metaskill_path=tmp_path / "SKILL.star",
            )
        }
        text = format_skill_catalog(catalog, metaskill_names=None)
        assert "(metaskill: starlark)" in text
        assert "### Metaskills" in text

    def test_local_only_catalog_omits_non_local_bullet(self, tmp_path):
        """All-local catalog should not mention 'outside the project directory'."""
        catalog = {
            "a": SkillInfo(name="a", description="A.", path=tmp_path, is_local=True)
        }
        text = format_skill_catalog(catalog)
        assert "outside the project directory" not in text

    def test_non_local_only_catalog_omits_local_bullet(self, tmp_path):
        """All-non-local catalog should not mention 'read the SKILL.md file directly'."""
        catalog = {
            "a": SkillInfo(name="a", description="A.", path=tmp_path, is_local=False)
        }
        text = format_skill_catalog(catalog)
        assert "SKILL.md file directly" not in text


# =========================================================================
# Integration: catalog in system prompt, --no-skills
# =========================================================================


class TestIntegration:
    def test_use_skill_tool_added_when_skills_exist(self, tmp_path):
        """build_tools() includes use_skill when catalog is non-empty."""
        from swival.agent import build_tools

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "pdf", "PDF processing.")
        catalog = discover_skills(str(tmp_path))

        tools = build_tools(
            resolved_commands={}, skills_catalog=catalog, commands_unrestricted=False
        )
        tool_names = [t["function"]["name"] for t in tools]
        assert "use_skill" in tool_names

    def test_use_skill_tool_not_added_when_no_skills(self, tmp_path):
        from swival.agent import build_tools

        catalog = discover_skills(str(tmp_path))
        assert catalog == {}

        tools = build_tools(
            resolved_commands={}, skills_catalog=catalog, commands_unrestricted=False
        )
        tool_names = [t["function"]["name"] for t in tools]
        assert "use_skill" not in tool_names

    def test_build_tools_skill_description_includes_names(self, tmp_path):
        """use_skill tool description lists available skill names."""
        from swival.agent import build_tools

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "pdf", "PDF processing.")
        _make_skill(skills_dir, "deploy", "Deploy to prod.")
        catalog = discover_skills(str(tmp_path))

        tools = build_tools(
            resolved_commands={}, skills_catalog=catalog, commands_unrestricted=False
        )
        skill_tool = [t for t in tools if t["function"]["name"] == "use_skill"][0]
        desc = skill_tool["function"]["description"]
        assert "deploy" in desc
        assert "pdf" in desc

    def test_build_tools_skill_enum(self, tmp_path):
        """use_skill name parameter has enum with catalog names."""
        from swival.agent import build_tools

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "pdf", "PDF processing.")
        _make_skill(skills_dir, "deploy", "Deploy to prod.")
        catalog = discover_skills(str(tmp_path))

        tools = build_tools(
            resolved_commands={}, skills_catalog=catalog, commands_unrestricted=False
        )
        skill_tool = [t for t in tools if t["function"]["name"] == "use_skill"][0]
        enum = skill_tool["function"]["parameters"]["properties"]["name"]["enum"]
        assert sorted(enum) == ["deploy", "pdf"]

    def test_build_tools_does_not_mutate_global_use_skill_tool(self, tmp_path):
        """Deep-copy ensures one catalog's enum/description doesn't leak."""
        from swival.agent import build_tools
        from swival.tools import USE_SKILL_TOOL

        original_desc = USE_SKILL_TOOL["function"]["description"]
        original_props = USE_SKILL_TOOL["function"]["parameters"]["properties"]["name"]
        assert "enum" not in original_props

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "pdf", "PDF processing.")
        catalog = discover_skills(str(tmp_path))

        build_tools(
            resolved_commands={}, skills_catalog=catalog, commands_unrestricted=False
        )

        # Global should be untouched.
        assert USE_SKILL_TOOL["function"]["description"] == original_desc
        assert (
            "enum" not in USE_SKILL_TOOL["function"]["parameters"]["properties"]["name"]
        )

    def test_build_tools_large_catalog_short_description(self, tmp_path):
        """When skill names exceed 200 chars, description uses count instead of listing."""
        from swival.agent import build_tools

        skills_dir = tmp_path / ".swival" / "skills"
        # Create enough skills that the joined names exceed 200 chars
        for i in range(30):
            name = f"skill-with-a-long-name-{i:02d}"
            _make_skill(skills_dir, name, f"Skill {i}.")
        catalog = discover_skills(str(tmp_path))
        assert len(catalog) == 30

        tools = build_tools(
            resolved_commands={}, skills_catalog=catalog, commands_unrestricted=False
        )
        skill_tool = [t for t in tools if t["function"]["name"] == "use_skill"][0]
        desc = skill_tool["function"]["description"]
        assert "30 skills available" in desc
        # Enum should still list all names
        enum = skill_tool["function"]["parameters"]["properties"]["name"]["enum"]
        assert len(enum) == 30


# =========================================================================
# Metaskill gating: activate_skill, assemble_system_prompt, inject_skill_mentions
# =========================================================================


class TestMetaskillGating:
    def test_activate_skill_no_metaskill_warning_when_disabled(self, tmp_path):
        """activate_skill should NOT emit 'call run_metaskill' when enabled_metaskills is empty."""
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill_with_metaskill(skills_dir, "ms")
        catalog = discover_skills(str(tmp_path))
        result = activate_skill("ms", catalog, [], enabled_metaskills=set())
        assert "run_metaskill" not in result
        assert "[Skill: ms activated]" in result

    def test_activate_skill_metaskill_warning_when_enabled(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill_with_metaskill(skills_dir, "ms")
        catalog = discover_skills(str(tmp_path))
        result = activate_skill("ms", catalog, [], enabled_metaskills={"ms"})
        assert "run_metaskill" in result

    def test_activate_skill_external_metaskill_no_warning_under_local_policy(
        self, tmp_path
    ):
        """External metaskill should NOT get run_metaskill warning when only local metaskills are enabled."""
        local_dir = tmp_path / ".swival" / "skills"
        _make_skill_with_metaskill(local_dir, "local-ms")
        ext_dir = tmp_path / "ext"
        _make_skill_with_metaskill(ext_dir, "ext-ms")
        local_catalog = discover_skills(str(tmp_path))
        ext_skill = SkillInfo(
            name="ext-ms",
            description="External metaskill.",
            path=ext_dir / "ext-ms",
            is_local=False,
            metaskill_path=ext_dir / "ext-ms" / "SKILL.star",
        )
        catalog = {**local_catalog, "ext-ms": ext_skill}
        # Only local-ms is in the enabled set (simulates local policy)
        enabled = {"local-ms"}
        result_local = activate_skill(
            "local-ms", catalog, [], enabled_metaskills=enabled
        )
        assert "run_metaskill" in result_local
        result_ext = activate_skill("ext-ms", catalog, [], enabled_metaskills=enabled)
        assert "run_metaskill" not in result_ext

    def test_assemble_system_prompt_metaskill_section_when_names_provided(
        self, tmp_path
    ):
        """assemble_system_prompt forwards metaskill_names to format_skill_catalog."""
        from swival.agent import assemble_system_prompt

        catalog = {
            "ms": SkillInfo(
                name="ms",
                description="A metaskill.",
                path=tmp_path,
                is_local=True,
                metaskill_path=tmp_path / "SKILL.star",
            )
        }
        prompt = assemble_system_prompt(
            base_dir=str(tmp_path),
            system_prompt=None,
            no_system_prompt=False,
            no_instructions=True,
            no_memory=True,
            skills_catalog=catalog,
            verbose=False,
            metaskill_names=["ms"],
        ).content
        assert "### Metaskills" in prompt
        assert "(metaskill: starlark)" in prompt

    def test_assemble_system_prompt_no_metaskill_section_when_empty_names(
        self, tmp_path
    ):
        """assemble_system_prompt with metaskill_names=[] suppresses metaskill content."""
        from swival.agent import assemble_system_prompt

        catalog = {
            "ms": SkillInfo(
                name="ms",
                description="A metaskill.",
                path=tmp_path,
                is_local=True,
                metaskill_path=tmp_path / "SKILL.star",
            )
        }
        prompt = assemble_system_prompt(
            base_dir=str(tmp_path),
            system_prompt=None,
            no_system_prompt=False,
            no_instructions=True,
            no_memory=True,
            skills_catalog=catalog,
            verbose=False,
            metaskill_names=[],
        ).content
        assert "### Metaskills" not in prompt
        assert "(metaskill:" not in prompt
        assert "ms: A metaskill." in prompt

    def test_inject_skill_mentions_no_metaskill_warning_when_disabled(self, tmp_path):
        """$skill-name auto-activation should NOT emit 'run_metaskill' when disabled."""
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill_with_metaskill(skills_dir, "deploy")
        catalog = discover_skills(str(tmp_path))
        activations = inject_skill_mentions(
            "Please $deploy the app",
            catalog,
            [],
            enabled_metaskills=set(),
        )
        assert len(activations) == 1
        name, result = activations[0]
        assert name == "deploy"
        assert "run_metaskill" not in result

    def test_inject_skill_mentions_metaskill_warning_when_enabled(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill_with_metaskill(skills_dir, "deploy")
        catalog = discover_skills(str(tmp_path))
        activations = inject_skill_mentions(
            "Please $deploy the app",
            catalog,
            [],
            enabled_metaskills={"deploy"},
        )
        assert len(activations) == 1
        _, result = activations[0]
        assert "run_metaskill" in result


# =========================================================================
# $skill-name mention extraction
# =========================================================================


class TestExtractSkillMentions:
    def _catalog(self, tmp_path, *names):
        catalog = {}
        for name in names:
            catalog[name] = SkillInfo(
                name=name, description=f"{name} skill.", path=tmp_path, is_local=True
            )
        return catalog

    def test_single_mention(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        assert extract_skill_mentions("please run $deploy now", catalog) == ["deploy"]

    def test_multiple_mentions(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy", "pdf")
        result = extract_skill_mentions("use $deploy and $pdf", catalog)
        assert result == ["deploy", "pdf"]

    def test_deduplication(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        result = extract_skill_mentions("$deploy then $deploy again", catalog)
        assert result == ["deploy"]

    def test_no_match_without_dollar(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        assert extract_skill_mentions("run deploy now", catalog) == []

    def test_no_match_unknown_skill(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        assert extract_skill_mentions("$unknown-skill", catalog) == []

    def test_boundary_after_name(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        # "deploys" shouldn't match "deploy"
        assert extract_skill_mentions("$deploys", catalog) == []

    def test_boundary_before_dollar(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        # word character before $ shouldn't match
        assert extract_skill_mentions("foo$deploy", catalog) == []

    def test_punctuation_after(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        assert extract_skill_mentions("run $deploy.", catalog) == ["deploy"]
        assert extract_skill_mentions("($deploy)", catalog) == ["deploy"]

    def test_at_end_of_string(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        assert extract_skill_mentions("run $deploy", catalog) == ["deploy"]

    def test_empty_catalog(self, tmp_path):
        assert extract_skill_mentions("$deploy", {}) == []

    def test_no_dollar_in_text(self, tmp_path):
        catalog = self._catalog(tmp_path, "deploy")
        assert extract_skill_mentions("nothing here", catalog) == []

    def test_single_char_skill(self, tmp_path):
        catalog = self._catalog(tmp_path, "x")
        assert extract_skill_mentions("use $x now", catalog) == ["x"]

    def test_hyphenated_name(self, tmp_path):
        catalog = self._catalog(tmp_path, "babysit-pr")
        assert extract_skill_mentions("run $babysit-pr", catalog) == ["babysit-pr"]


# =========================================================================
# Skill mention injection
# =========================================================================


class TestInjectSkillMentions:
    def test_injects_matching_skills(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy.", "# Deploy steps\n1. do it")
        catalog = discover_skills(str(tmp_path))
        roots: list[Path] = []

        results = inject_skill_mentions("run $deploy", catalog, roots)
        assert len(results) == 1
        name, body = results[0]
        assert name == "deploy"
        assert "[Skill: deploy activated]" in body
        assert "# Deploy steps" in body

    def test_returns_empty_when_no_mentions(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy.", "# Deploy steps")
        catalog = discover_skills(str(tmp_path))
        roots: list[Path] = []

        assert inject_skill_mentions("no mentions here", catalog, roots) == []

    def test_multiple_skills_injected(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy.", "# Deploy")
        _make_skill(skills_dir, "test-e2e", "E2E tests.", "# E2E testing")
        catalog = discover_skills(str(tmp_path))
        roots: list[Path] = []

        results = inject_skill_mentions("$deploy and $test-e2e", catalog, roots)
        assert len(results) == 2
        names = [n for n, _ in results]
        assert names == ["deploy", "test-e2e"]
        assert "[Skill: deploy activated]" in results[0][1]
        assert "[Skill: test-e2e activated]" in results[1][1]


# =========================================================================
# Auto-injection in agent loop
# =========================================================================


class TestAgentLoopSkillInjection:
    """Test that run_agent_loop auto-injects skills from $mentions."""

    def test_skill_mention_injects_message(self, tmp_path, monkeypatch):
        """When user message contains $skill-name, an assistant+tool pair is injected."""
        from swival.skills import discover_skills
        from swival.agent import run_agent_loop
        from swival.thinking import ThinkingState
        from swival.todo import TodoState

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy app.", "# Deploy procedure")
        catalog = discover_skills(str(tmp_path))

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "please $deploy"},
        ]

        # Mock call_llm to return a final answer immediately
        class FakeMsg:
            content = "Done."
            tool_calls = None

        def fake_call_llm(*args, **kwargs):
            return FakeMsg(), "stop"

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)

        run_agent_loop(
            messages,
            [],
            api_base="http://localhost",
            model_id="test",
            max_turns=1,
            max_output_tokens=1024,
            temperature=0.0,
            top_p=None,
            seed=None,
            context_length=None,
            base_dir=str(tmp_path),
            thinking_state=ThinkingState(),
            todo_state=TodoState(),
            resolved_commands={},
            skills_catalog=catalog,
            skill_read_roots=[],
            extra_write_roots=[],
            files_mode="some",
            verbose=False,
            llm_kwargs={},
        )

        # system, user, assistant(tool_call), tool(result), assistant(answer)
        assert len(messages) >= 5
        # Synthetic assistant message with use_skill tool_call
        assistant_msg = messages[2]
        assert assistant_msg["role"] == "assistant"
        assert len(assistant_msg["tool_calls"]) == 1
        tc = assistant_msg["tool_calls"][0]
        assert tc["function"]["name"] == "use_skill"
        import json as _json

        assert _json.loads(tc["function"]["arguments"]) == {"name": "deploy"}
        # Tool result with skill instructions
        tool_msg = messages[3]
        assert tool_msg["role"] == "tool"
        assert tool_msg["tool_call_id"].startswith("auto_skill_deploy_")
        assert "[Skill: deploy activated]" in tool_msg["content"]
        assert "# Deploy procedure" in tool_msg["content"]

    def test_no_injection_without_dollar(self, tmp_path, monkeypatch):
        """No extra messages when user doesn't use $ mentions."""
        from swival.skills import discover_skills
        from swival.agent import run_agent_loop
        from swival.thinking import ThinkingState
        from swival.todo import TodoState

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy app.", "# Deploy procedure")
        catalog = discover_skills(str(tmp_path))

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "please deploy the app"},
        ]

        class FakeMsg:
            content = "Done."
            tool_calls = None

        def fake_call_llm(*args, **kwargs):
            return FakeMsg(), "stop"

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)

        run_agent_loop(
            messages,
            [],
            api_base="http://localhost",
            model_id="test",
            max_turns=1,
            max_output_tokens=1024,
            temperature=0.0,
            top_p=None,
            seed=None,
            context_length=None,
            base_dir=str(tmp_path),
            thinking_state=ThinkingState(),
            todo_state=TodoState(),
            resolved_commands={},
            skills_catalog=catalog,
            skill_read_roots=[],
            extra_write_roots=[],
            files_mode="some",
            verbose=False,
            llm_kwargs={},
        )

        # No injection: system, user, assistant (3 messages)
        assert len(messages) == 3
        assert messages[1]["content"] == "please deploy the app"

    def test_injection_is_compactable(self, tmp_path, monkeypatch):
        """Auto-injected skill forms an assistant+tool turn that compaction can drop."""
        from swival.agent import group_into_turns, is_pinned

        skill_tc_id = "auto_skill_deploy"
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "please $deploy"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": skill_tc_id,
                        "type": "function",
                        "function": {
                            "name": "use_skill",
                            "arguments": '{"name": "deploy"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": skill_tc_id,
                "content": "[Skill: deploy activated]\n\n# Long body...",
            },
        ]

        turns = group_into_turns(messages)
        # system, user, assistant+tool
        assert len(turns) == 3
        # The assistant+tool turn should NOT be pinned (droppable by compaction)
        skill_turn = turns[2]
        assert not is_pinned(skill_turn)
        # The user turn should be pinned
        assert is_pinned(turns[1])

    def test_activation_errors_surfaced(self, tmp_path):
        """inject_skill_mentions includes activation errors instead of silently dropping."""
        catalog = {
            "broken": SkillInfo(
                name="broken",
                description="Broken skill.",
                path=tmp_path / "nonexistent",
                is_local=True,
            ),
        }
        roots: list[Path] = []
        results = inject_skill_mentions("use $broken", catalog, roots)
        assert len(results) == 1
        name, body = results[0]
        assert name == "broken"
        assert "error:" in body

    def test_multi_skill_separate_tool_calls(self, tmp_path, monkeypatch):
        """Multiple $mentions produce one tool_call per skill, not a comma-joined name."""
        from swival.skills import discover_skills
        from swival.agent import run_agent_loop
        from swival.thinking import ThinkingState
        from swival.todo import TodoState

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy.", "# Deploy")
        _make_skill(skills_dir, "test-e2e", "Tests.", "# E2E")
        catalog = discover_skills(str(tmp_path))

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "$deploy and $test-e2e"},
        ]

        class FakeMsg:
            content = "Done."
            tool_calls = None

        def fake_call_llm(*args, **kwargs):
            return FakeMsg(), "stop"

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)

        run_agent_loop(
            messages,
            [],
            api_base="http://localhost",
            model_id="test",
            max_turns=1,
            max_output_tokens=1024,
            temperature=0.0,
            top_p=None,
            seed=None,
            context_length=None,
            base_dir=str(tmp_path),
            thinking_state=ThinkingState(),
            todo_state=TodoState(),
            resolved_commands={},
            skills_catalog=catalog,
            skill_read_roots=[],
            extra_write_roots=[],
            files_mode="some",
            verbose=False,
            llm_kwargs={},
        )

        # system, user, assistant(2 tool_calls), tool(deploy), tool(test-e2e), assistant(answer)
        assert len(messages) >= 6
        assistant_msg = messages[2]
        assert assistant_msg["role"] == "assistant"
        assert len(assistant_msg["tool_calls"]) == 2
        # Each tool_call has a single skill name (not comma-joined)
        tc_names = [tc["function"]["name"] for tc in assistant_msg["tool_calls"]]
        assert tc_names == ["use_skill", "use_skill"]
        import json

        tc_args = [
            json.loads(tc["function"]["arguments"])["name"]
            for tc in assistant_msg["tool_calls"]
        ]
        assert tc_args == ["deploy", "test-e2e"]
        # Two separate tool results
        assert messages[3]["role"] == "tool"
        assert messages[4]["role"] == "tool"
        assert "[Skill: deploy activated]" in messages[3]["content"]
        assert "[Skill: test-e2e activated]" in messages[4]["content"]

    def test_auto_activation_recorded_in_report(self, tmp_path, monkeypatch):
        """Auto-activated skills are recorded in the JSON report."""
        from swival.skills import discover_skills
        from swival.agent import run_agent_loop
        from swival.thinking import ThinkingState
        from swival.todo import TodoState
        from swival.report import ReportCollector

        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "deploy", "Deploy app.", "# Deploy procedure")
        catalog = discover_skills(str(tmp_path))

        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "please $deploy"},
        ]

        class FakeMsg:
            content = "Done."
            tool_calls = None

        def fake_call_llm(*args, **kwargs):
            return FakeMsg(), "stop"

        monkeypatch.setattr("swival.agent.call_llm", fake_call_llm)

        report = ReportCollector()
        run_agent_loop(
            messages,
            [],
            api_base="http://localhost",
            model_id="test",
            max_turns=1,
            max_output_tokens=1024,
            temperature=0.0,
            top_p=None,
            seed=None,
            context_length=None,
            base_dir=str(tmp_path),
            thinking_state=ThinkingState(),
            todo_state=TodoState(),
            resolved_commands={},
            skills_catalog=catalog,
            skill_read_roots=[],
            extra_write_roots=[],
            files_mode="some",
            verbose=False,
            llm_kwargs={},
            report=report,
        )

        # Report should have recorded the auto-activated use_skill call
        assert "use_skill" in report.tool_stats
        assert report.tool_stats["use_skill"]["succeeded"] == 1
        assert report.skills_used == ["deploy"]
        # Should have a tool_call event
        tool_events = [e for e in report.events if e["type"] == "tool_call"]
        assert len(tool_events) == 1
        assert tool_events[0]["name"] == "use_skill"
        assert tool_events[0]["arguments"] == {"name": "deploy"}


# =========================================================================
# strip_markdown_comments
# =========================================================================


class TestStripMarkdownComments:
    def test_basic(self):
        assert strip_markdown_comments("hello <!-- gone --> world") == "hello  world"

    def test_multiline(self):
        text = "before\n<!-- line1\nline2\nline3 -->\nafter"
        assert strip_markdown_comments(text) == "before\n\nafter"

    def test_empty_comment(self):
        assert strip_markdown_comments("a<!---->b") == "ab"

    def test_no_comments(self):
        text = "plain text with no comments"
        assert strip_markdown_comments(text) == text

    def test_multiple_comments(self):
        text = "a <!-- x --> b <!-- y --> c"
        assert strip_markdown_comments(text) == "a  b  c"

    def test_in_fenced_code_block(self):
        text = "```\n<!-- comment -->\n```"
        assert strip_markdown_comments(text) == "```\n\n```"

    def test_unclosed_comment_preserved(self):
        text = "hello <!-- unclosed"
        assert strip_markdown_comments(text) == text


# =========================================================================
# Comment stripping in skill body and description
# =========================================================================


class TestSkillCommentStripping:
    def test_skill_body_comments_stripped(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        body = "# Visible\n<!-- hidden comment -->\nAlso visible."
        _make_skill(skills_dir, "strip-test", "A skill.", body)
        catalog = discover_skills(str(tmp_path))

        result = activate_skill("strip-test", catalog, [])
        assert "Visible" in result
        assert "Also visible." in result
        assert "hidden comment" not in result

    @pytest.mark.parametrize("style", ["|", ">"])
    def test_long_block_description_falls_back_to_first_paragraph(
        self, tmp_path, style
    ):
        block = f"{style}\n  Short\n  summary.\n\n  " + "x" * 1024
        _make_skill(tmp_path / ".swival" / "skills", "long-desc", block)
        catalog = discover_skills(str(tmp_path))
        assert catalog["long-desc"].description.split() == ["Short", "summary."]

    def test_skill_description_comments_stripped(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        _make_skill(skills_dir, "desc-test", "<!-- hidden -->visible desc")
        catalog = discover_skills(str(tmp_path))

        assert catalog["desc-test"].description == "visible desc"
        catalog_text = format_skill_catalog(catalog)
        assert "hidden" not in catalog_text
        assert "visible desc" in catalog_text

    def test_skill_description_comment_only_skipped(self, tmp_path):
        skills_dir = tmp_path / ".swival" / "skills"
        skill_dir = skills_dir / "empty-desc"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: empty-desc\ndescription: <!-- only a comment -->\n---\n\nBody",
            encoding="utf-8",
        )
        catalog = discover_skills(str(tmp_path))
        assert "empty-desc" not in catalog
