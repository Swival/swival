"""Configuration file loading and merging for swival.

Reads TOML config from ~/.config/swival/config.toml (global) and
<base_dir>/swival.toml (project). Precedence: CLI > project > global > defaults.
"""

import argparse
import json
import os
import re
import shlex
import sys
import threading
import tomllib
from pathlib import Path
from typing import Any


from .report import ConfigError  # noqa: F401 — re-export for convenience

_UNSET = object()  # Sentinel for "not set by CLI"


# --- Schema ---

SANDBOX_MODES = ("builtin", "nono")
NETWORK_MODES = ("full", "provider-only", "none")
REASONING_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "default")
INITIAL_TOOL_CHOICES = ("auto", "required")

PROFILE_KEYS: set[str] = {
    "description",
    "provider",
    "model",
    "api_key",
    "user_agent",
    "base_url",
    "aws_profile",
    "project",
    "location",
    "max_output_tokens",
    "max_context_tokens",
    "temperature",
    "top_p",
    "seed",
    "extra_body",
    "reasoning_effort",
    "sanitize_thinking",
    "show_thinking",
}

_PROFILE_METADATA_KEYS: set[str] = {"description"}

# A profile with acp_agent starts an external ACP agent instead of configuring an LLM, so it only takes these keys.
ACP_PROFILE_KEYS: set[str] = {
    "description",
    "acp_agent",
    "acp_mode",
    "model",
    "reasoning_effort",
    "show_thinking",
}

CONFIG_KEYS: dict[str, type | tuple[type, ...]] = {
    "provider": str,
    "model": str,
    "api_key": str,
    "user_agent": str,
    "base_url": str,
    "aws_profile": str,
    "project": str,
    "location": str,
    "decision_model": str,
    "decision_base_url": str,
    "decision_api_key": str,
    "model_routing": bool,
    "routing_profiles": list,
    "max_output_tokens": int,
    "max_context_tokens": int,
    "max_output_lines": int,
    "max_output_kb": int,
    "temperature": (int, float),
    "top_p": (int, float),
    "seed": int,
    "max_turns": int,
    "retries": int,
    "provider_timeout": int,
    "initial_tool_choice": str,
    "system_prompt": str,
    "no_system_prompt": bool,
    "files": str,
    "commands": (str, list),
    "yolo": bool,
    "allowed_dirs": list,
    "allowed_dirs_ro": list,
    "network": str,
    "sandbox": str,
    "nono_profile": str,
    "nono_rollback": bool,
    "nono_block_net": bool,
    "nono_allow_domain": list,
    "nono_network_profile": str,
    "nono_credential": list,
    "nono_audit_integrity": bool,
    "no_read_guard": bool,
    "no_instructions": bool,
    "instructions_full": bool,
    "no_skills": bool,
    "skills_dir": list,
    "no_history": bool,
    "no_memory": bool,
    "memory_full": bool,
    "no_continue": bool,
    "color": bool,
    "quiet": bool,
    "llm_filter": str,
    "reviewer": str,
    "self_review": bool,
    "review_prompt": str,
    "objective": str,
    "verify": str,
    "max_review_rounds": int,
    "proactive_summaries": bool,
    "no_mcp": bool,
    "no_a2a": bool,
    "extra_body": dict,
    "reasoning_effort": str,
    "cache": bool,
    "prompt_cache": bool,
    "sanitize_thinking": bool,
    "show_thinking": bool,
    "cache_dir": str,
    "serve_name": str,
    "serve_description": str,
    "encrypt_secrets": bool,
    "encrypt_secrets_key": str,
    "encrypt_secrets_tweak": str,
    "lifecycle_command": str,
    "lifecycle_timeout": int,
    "lifecycle_fail_closed": bool,
    "no_lifecycle": bool,
    "command_middleware": str,
    "subagents": bool,
    "approved_buckets": list,
    "oneshot_commands": bool,
    "trace_dir": str,
    "metaskills": str,
    "defer_mcp_schemas": bool,
    "web_search": bool,
    "web_search_providers": list,
}

_LIST_OF_STR_KEYS = {
    "allowed_dirs",
    "allowed_dirs_ro",
    "skills_dir",
    "approved_buckets",
    "nono_allow_domain",
    "nono_credential",
    "web_search_providers",
}

# Config key -> argparse dest (only where they differ)
_CONFIG_TO_ARGPARSE: dict[str, str] = {
    "allowed_dirs": "add_dir",
    "allowed_dirs_ro": "add_dir_ro",
    "project": "gcp_project",
}

# Boolean keys that are negated when mapping CLI/config to Session kwargs.
# Shared by args_to_session_kwargs() and config_to_session_kwargs().
_INVERT_BOOL_KEYS: dict[str, str] = {
    "no_read_guard": "read_guard",
    "no_history": "history",
    "no_memory": "memory",
    "no_continue": "continue_here",
    "no_lifecycle": "lifecycle_enabled",
    "quiet": "verbose",
}

# The REPL has a human in the loop who can extend the budget with /continue.
# Unattended runs get a larger budget because nobody can extend it.
REPL_MAX_TURNS = 200
ONESHOT_MAX_TURNS = 250

# Argparse dest -> hardcoded default
_ARGPARSE_DEFAULTS: dict[str, Any] = {
    "provider": "lmstudio",
    "model": None,
    "api_key": None,
    "user_agent": None,
    "base_url": None,
    "decision_model": None,
    "decision_base_url": None,
    "decision_api_key": None,
    "model_routing": False,
    "routing_profiles": None,
    "max_output_tokens": 32768,
    "max_context_tokens": None,
    "max_output_lines": 2000,
    "max_output_kb": 50,
    "temperature": None,
    "top_p": None,
    "seed": None,
    "max_turns": None,
    "retries": 5,
    "provider_timeout": 900,
    "initial_tool_choice": "auto",
    "system_prompt": None,
    "no_system_prompt": False,
    "files": "some",
    "commands": "all",
    "yolo": False,
    "add_dir": [],
    "add_dir_ro": [],
    "network": "full",
    "sandbox": "builtin",
    "nono_profile": None,
    "nono_rollback": False,
    "nono_block_net": False,
    "nono_allow_domain": [],
    "nono_network_profile": None,
    "nono_credential": [],
    "nono_audit_integrity": False,
    "no_read_guard": False,
    "no_instructions": False,
    "instructions_full": False,
    "no_skills": False,
    "skills_dir": [],
    "no_history": False,
    "no_memory": False,
    "memory_full": False,
    "no_continue": False,
    "color": False,
    "no_color": False,
    "quiet": False,
    "llm_filter": None,
    "reviewer": None,
    "self_review": False,
    "review_prompt": None,
    "objective": None,
    "verify": None,
    "max_review_rounds": 15,
    "proactive_summaries": False,
    "no_mcp": False,
    "mcp_config": None,
    "no_a2a": False,
    "a2a_config": None,
    "extra_body": None,
    "reasoning_effort": None,
    "sanitize_thinking": False,
    "show_thinking": False,
    "cache": False,
    "prompt_cache": True,
    "cache_dir": None,
    "serve_name": None,
    "serve_description": None,
    "encrypt_secrets": False,
    "no_encrypt_secrets": False,
    "encrypt_secrets_key": None,
    "encrypt_secrets_tweak": None,
    "lifecycle_command": None,
    "lifecycle_timeout": 300,
    "lifecycle_fail_closed": False,
    "no_lifecycle": False,
    "command_middleware": None,
    "aws_profile": None,
    "gcp_project": None,
    "location": None,
    "approved_buckets": [],
    "oneshot_commands": False,
    "trace_dir": None,
    "metaskills": "local",
    "defer_mcp_schemas": True,
    "web_search": True,
    "web_search_providers": None,
}


# --- Internal helpers ---


def global_config_dir() -> Path:
    """Return the global config directory, respecting XDG_CONFIG_HOME."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "swival"
    return Path.home() / ".config" / "swival"


def find_project_root(start: Path) -> Path:
    """Walk start and its parents looking for .git or swival.toml.

    Returns the first directory that contains either, or start if none found.
    """
    resolved = start.resolve()
    current = resolved
    while True:
        if (current / ".git").exists() or (current / "swival.toml").exists():
            return current
        parent = current.parent
        if parent == current:
            return resolved
        current = parent


def _type_name(expected: type | tuple[type, ...]) -> str:
    """Format an expected type spec as a human-readable string."""
    if expected is list:
        return "list"
    if isinstance(expected, tuple):
        return " or ".join(t.__name__ for t in expected)
    return expected.__name__


def _check_type(value, expected: type | tuple[type, ...], label: str) -> None:
    """Like isinstance, but True and False don't count as numbers."""
    if (isinstance(value, bool) and expected is not bool) or not isinstance(
        value, expected
    ):
        raise ConfigError(
            f"{label} expected {_type_name(expected)}, got {type(value).__name__}"
        )


def _validate_config(config: dict, source: str) -> None:
    """Validate types and mutual exclusions in a parsed config dict.

    Raises ConfigError for type mismatches or invalid combinations.
    Prints warnings for unknown keys.
    """
    for key, value in config.items():
        if key not in CONFIG_KEYS:
            print(f"warning: {source}: unknown config key {key!r}", file=sys.stderr)
            continue

        _check_type(value, CONFIG_KEYS[key], f"{source}: {key!r}")
        if key == "files":
            if value not in ("none", "some", "all"):
                raise ConfigError(
                    f"{source}: 'files' must be 'none', 'some', or 'all', got {value!r}"
                )
        if key == "commands":
            if isinstance(value, str) and value not in ("all", "none", "ask"):
                raise ConfigError(
                    f"{source}: 'commands' must be 'all', 'none', 'ask', or a list of command names, "
                    f"got {value!r}"
                )
            if isinstance(value, list):
                for i, elem in enumerate(value):
                    if not isinstance(elem, str):
                        raise ConfigError(
                            f"{source}: commands[{i}]: expected string, got {type(elem).__name__}"
                        )

        if key == "provider_timeout" and value <= 0:
            raise ConfigError(f"{source}: 'provider_timeout' must be > 0")

        # Validate list element types
        if key in _LIST_OF_STR_KEYS:
            for i, elem in enumerate(value):
                if not isinstance(elem, str):
                    raise ConfigError(
                        f"{source}: {key}[{i}]: expected string, got {type(elem).__name__}"
                    )

    # Validate sandbox enum value
    if "sandbox" in config and config["sandbox"] not in SANDBOX_MODES:
        raise ConfigError(
            f"{source}: 'sandbox' must be one of {SANDBOX_MODES!r}, "
            f"got {config['sandbox']!r}"
        )

    if "web_search_providers" in config:
        from .websearch import validate_providers

        validate_providers(
            config["web_search_providers"], f"{source}: web_search_providers"
        )

    # Validate network enum value
    if "network" in config and config["network"] not in NETWORK_MODES:
        raise ConfigError(
            f"{source}: 'network' must be one of {NETWORK_MODES!r}, "
            f"got {config['network']!r}"
        )

    # Validate reasoning_effort enum value
    if (
        "reasoning_effort" in config
        and config["reasoning_effort"] not in REASONING_LEVELS
    ):
        raise ConfigError(
            f"{source}: 'reasoning_effort' must be one of {REASONING_LEVELS!r}, "
            f"got {config['reasoning_effort']!r}"
        )

    if (
        "initial_tool_choice" in config
        and config["initial_tool_choice"] not in INITIAL_TOOL_CHOICES
    ):
        raise ConfigError(
            f"{source}: 'initial_tool_choice' must be one of "
            f"{INITIAL_TOOL_CHOICES!r}, got {config['initial_tool_choice']!r}"
        )

    # Mutual exclusion: system_prompt + no_system_prompt
    if config.get("system_prompt") and config.get("no_system_prompt"):
        raise ConfigError(
            f"{source}: 'system_prompt' and 'no_system_prompt' are mutually exclusive"
        )


# Matches absolute (/…), home (~…), explicit-relative (./… or ../…), and any
# relative path whose first segment contains a / (scripts/…, .rtk/…).
# Bare command names (python3, swival) contain no / and don't match.
_PATH_LIKE = re.compile(r"^(?:[/~]|\.\.?/|[^/]+/)")


def _resolve_command_string(
    value: str, config_dir: Path, source: str, label: str
) -> str:
    """Shell-split *value*, resolve path-like first tokens against *config_dir*."""
    try:
        parts = shlex.split(value)
    except ValueError as e:
        raise ConfigError(f"{source}: malformed {label}: {e}")
    if not parts:
        raise ConfigError(f"{source}: {label} is empty")
    exe = parts[0]
    if _PATH_LIKE.match(exe):
        expanded = Path(exe).expanduser()
        if expanded.is_absolute():
            parts[0] = str(expanded)
        else:
            parts[0] = str((config_dir / expanded).resolve())
    return shlex.join(parts)


def _resolve_config_command(
    config: dict, key: str, config_dir: Path, source: str
) -> None:
    """Shell-split a command config value, resolve only path-like first tokens."""
    config[key] = _resolve_command_string(
        config[key], config_dir, source, f"{key} command"
    )


def _resolve_command_model(config: dict, config_dir: Path, source: str) -> None:
    """Shell-split the model value when provider=command, resolve path-like first tokens."""
    if config.get("provider") != "command" or "model" not in config:
        return
    config["model"] = _resolve_command_string(
        config["model"], config_dir, source, "command model"
    )


def _resolve_paths(config: dict, config_dir: Path, source: str = "") -> None:
    """Resolve relative paths in config against the config file's parent directory.

    Applies expanduser() before checking is_absolute(), so that ~/... paths
    expand to the user's home directory instead of becoming <config_dir>/~/...
    """
    for key in ("allowed_dirs", "allowed_dirs_ro", "skills_dir"):
        if key in config:
            resolved = []
            for p in config[key]:
                expanded = Path(p).expanduser()
                if expanded.is_absolute():
                    resolved.append(str(expanded))
                else:
                    resolved.append(str(config_dir / p))
            config[key] = resolved

    for cmd_key in (
        "llm_filter",
        "reviewer",
        "lifecycle_command",
        "command_middleware",
    ):
        if cmd_key in config:
            _resolve_config_command(config, cmd_key, config_dir, source)

    _resolve_command_model(config, config_dir, source)
    # Profile bodies are overlaid verbatim later, so resolve their command
    # models here too.
    profiles = config.get("profiles")
    if isinstance(profiles, dict):
        for body in profiles.values():
            if isinstance(body, dict):
                _resolve_command_model(body, config_dir, source)
                if isinstance(body.get("acp_agent"), str):
                    _resolve_config_command(body, "acp_agent", config_dir, source)

    for key in ("objective", "verify", "cache_dir"):
        if key in config:
            p = Path(config[key]).expanduser()
            if p.is_absolute():
                config[key] = str(p)
            else:
                config[key] = str(config_dir / config[key])


def _validate_profiles(
    profiles: dict, source: str, keys: set[str] = PROFILE_KEYS
) -> None:
    """Validate the [profiles.*] tables from a config file.

    Each profile must be a table containing only *keys*.
    """
    if not isinstance(profiles, dict):
        raise ConfigError(f"{source}: 'profiles' must be a table of tables")
    for name, body in profiles.items():
        if not isinstance(body, dict):
            raise ConfigError(
                f"{source}: profiles.{name} must be a table, got {type(body).__name__}"
            )
        for key, value in body.items():
            if key not in keys:
                allowed = ", ".join(sorted(keys))
                raise ConfigError(
                    f"{source}: profiles.{name}: '{key}' is not allowed in a profile. "
                    f"Profiles only support LLM-related keys: {allowed}"
                )
            if key in _PROFILE_METADATA_KEYS:
                if not isinstance(value, str):
                    raise ConfigError(
                        f"{source}: profiles.{name}.{key} expected str, "
                        f"got {type(value).__name__}"
                    )
                continue
            _check_type(
                value, CONFIG_KEYS.get(key, str), f"{source}: profiles.{name}.{key}"
            )
        if (
            "reasoning_effort" in body
            and body["reasoning_effort"] not in REASONING_LEVELS
        ):
            raise ConfigError(
                f"{source}: profiles.{name}.reasoning_effort must be one of "
                f"{REASONING_LEVELS!r}, got {body['reasoning_effort']!r}"
            )


def _check_api_key_in_git(config: dict, config_path: Path) -> None:
    """Warn if an API key is set in a project config (or its profiles) inside a git repo."""
    found = []
    if "api_key" in config:
        found.append("api_key")
    elif any(
        "api_key" in body
        for body in config.get("profiles", {}).values()
        if isinstance(body, dict)
    ):
        found.append("api_key in a profile")
    if "decision_api_key" in config:
        found.append("decision_api_key")
    if not found:
        return
    # Walk up from config file looking for .git
    parent = config_path.parent
    while parent != parent.parent:
        if (parent / ".git").exists():
            where = "' and '".join(found)
            print(
                f"warning: {config_path}: '{where}' in a git-tracked project config "
                f"may be committed accidentally. Consider using an environment variable.",
                file=sys.stderr,
            )
            return
        parent = parent.parent


def _load_single(path: Path, label: str) -> dict:
    """Load and validate a single TOML config file. Returns empty dict if missing."""
    if not path.is_file():
        return {}
    try:
        with open(path, "rb") as f:
            config = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{label}: invalid TOML: {e}") from e
    except UnicodeDecodeError as e:
        raise ConfigError(
            f"{label}: the file is not UTF-8, save it with that encoding: {e}"
        ) from e

    # Extract nested tables before flat-key validation
    mcp_servers = config.pop("mcp_servers", None)
    a2a_servers = config.pop("a2a_servers", None)
    serve_skills = config.pop("serve_skills", None)
    encrypt_patterns = config.pop("encrypt_secrets_patterns", None)
    profiles = config.pop("profiles", None)
    active_profile = config.pop("active_profile", None)
    audit_section = config.pop("audit", None)

    # Strip unknown keys after warning (keep only known ones for downstream)
    _validate_config(config, label)
    known = {k: v for k, v in config.items() if k in CONFIG_KEYS}

    # Re-attach mcp_servers if present
    if mcp_servers is not None:
        if not isinstance(mcp_servers, dict):
            raise ConfigError(f"{label}: 'mcp_servers' must be a table")
        _validate_mcp_server_configs(mcp_servers, label)
        known["mcp_servers"] = mcp_servers

    # Re-attach a2a_servers if present
    if a2a_servers is not None:
        if not isinstance(a2a_servers, dict):
            raise ConfigError(f"{label}: 'a2a_servers' must be a table")
        _validate_a2a_server_configs(a2a_servers, label)
        known["a2a_servers"] = a2a_servers

    # Re-attach serve_skills if present
    if serve_skills is not None:
        if not isinstance(serve_skills, list):
            raise ConfigError(f"{label}: 'serve_skills' must be an array of tables")
        _validate_serve_skills(serve_skills, label)
        known["serve_skills"] = serve_skills

    # Re-attach encrypt_secrets_patterns if present
    if encrypt_patterns is not None:
        if not isinstance(encrypt_patterns, list):
            raise ConfigError(
                f"{label}: 'encrypt_secrets_patterns' must be an array of tables"
            )
        for i, pat in enumerate(encrypt_patterns):
            if not isinstance(pat, dict):
                raise ConfigError(
                    f"{label}: encrypt_secrets_patterns[{i}]: expected a table"
                )
            for req in ("name", "prefix", "body_regex"):
                if req not in pat:
                    raise ConfigError(
                        f"{label}: encrypt_secrets_patterns[{i}]: missing required key {req!r}"
                    )
                if not isinstance(pat[req], str):
                    raise ConfigError(
                        f"{label}: encrypt_secrets_patterns[{i}]: {req!r} must be a string"
                    )
        known["encrypt_secrets_patterns"] = encrypt_patterns

    # Re-attach profiles if present
    if profiles is not None:
        # A file may hold only part of a profile that another file completes, so the kind of each profile is only checked after merging.
        _validate_profiles(profiles, label, PROFILE_KEYS | ACP_PROFILE_KEYS)
        known["profiles"] = profiles

    # Re-attach active_profile if present
    if active_profile is not None:
        if not isinstance(active_profile, str):
            raise ConfigError(
                f"{label}: 'active_profile' must be a string, "
                f"got {type(active_profile).__name__}"
            )
        known["active_profile"] = active_profile

    # Re-attach audit if present
    if audit_section is not None:
        if not isinstance(audit_section, dict):
            raise ConfigError(f"{label}: 'audit' must be a table")
        allowed_audit_keys = {"force_review", "patch_max_turns"}
        for key in audit_section:
            if key not in allowed_audit_keys:
                allowed = ", ".join(sorted(allowed_audit_keys))
                raise ConfigError(
                    f"{label}: unknown key 'audit.{key}'. Allowed keys: {allowed}"
                )
        force_review = audit_section.get("force_review", [])
        if not isinstance(force_review, list):
            raise ConfigError(
                f"{label}: 'audit.force_review' must be a list of strings, "
                f"got {type(force_review).__name__}"
            )
        for i, glob in enumerate(force_review):
            if not isinstance(glob, str):
                raise ConfigError(
                    f"{label}: audit.force_review[{i}]: expected string, "
                    f"got {type(glob).__name__}"
                )
        if "patch_max_turns" in audit_section:
            patch_max_turns = audit_section["patch_max_turns"]
            if isinstance(patch_max_turns, bool) or not isinstance(
                patch_max_turns, int
            ):
                raise ConfigError(
                    f"{label}: 'audit.patch_max_turns' must be an integer >= 1, "
                    f"got {type(patch_max_turns).__name__}"
                )
            if patch_max_turns < 1:
                raise ConfigError(
                    f"{label}: 'audit.patch_max_turns' must be an integer >= 1"
                )
        known["audit"] = audit_section

    return known


# --- MCP config helpers ---


_MCP_SERVER_FIELD_TYPES: dict[str, type | tuple[type, ...]] = {
    "command": str,
    "url": str,
    "type": str,
    "transport": str,
    "args": list,
    "env": dict,
    "headers": dict,
    "python_tools": list,
    "startup_timeout": (int, float),
}


def _validate_mcp_server_configs(servers: dict, source: str) -> None:
    """Validate structure and field types of MCP server configurations."""
    from .mcp_client import is_known_transport, validate_server_name

    for name, cfg in servers.items():
        validate_server_name(name)
        if not isinstance(cfg, dict):
            raise ConfigError(f"{source}: mcp_servers.{name} must be a table")
        has_command = "command" in cfg
        has_url = "url" in cfg
        if not has_command and not has_url:
            raise ConfigError(
                f"{source}: mcp_servers.{name} must have 'command' or 'url'"
            )
        if has_command and has_url:
            raise ConfigError(
                f"{source}: mcp_servers.{name} cannot have both 'command' and 'url'"
            )

        # Validate field types
        prefix = f"{source}: mcp_servers.{name}"
        for field, expected in _MCP_SERVER_FIELD_TYPES.items():
            if field in cfg:
                _check_type(cfg[field], expected, f"{prefix}.{field}:")
        # This also rules out nan and inf, which would break the startup wait.
        if "startup_timeout" in cfg and not (
            0 < cfg["startup_timeout"] <= threading.TIMEOUT_MAX
        ):
            raise ConfigError(
                f"{prefix}.startup_timeout: must be a positive number of seconds"
            )

        for field in ("type", "transport"):
            if field in cfg and not is_known_transport(cfg[field]):
                raise ConfigError(
                    f"{prefix}.{field}: unknown transport {cfg[field]!r}, "
                    f"expected 'http', 'sse' or 'stdio'"
                )

        # Validate list element types
        for list_field in ("args", "python_tools"):
            for i, elem in enumerate(cfg.get(list_field, ())):
                if not isinstance(elem, str):
                    raise ConfigError(
                        f"{prefix}.{list_field}[{i}]: expected string, "
                        f"got {type(elem).__name__}"
                    )

        # Validate dict value types
        for dict_field in ("env", "headers"):
            if dict_field in cfg:
                for k, v in cfg[dict_field].items():
                    if not isinstance(v, str):
                        raise ConfigError(
                            f"{prefix}.{dict_field}.{k}: expected string, "
                            f"got {type(v).__name__}"
                        )


def load_mcp_json(path: Path) -> dict[str, dict]:
    """Load MCP server configs from an MCP JSON file.

    Returns a dict of server_name -> server_config.
    Raises ConfigError on invalid JSON or structure.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(f"{path}: cannot read file: {e}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path}: invalid JSON: {e}")

    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a JSON object at top level")

    servers_raw = data.get("mcpServers", {})
    if not isinstance(servers_raw, dict):
        raise ConfigError(f"{path}: 'mcpServers' must be a JSON object")

    _validate_mcp_server_configs(servers_raw, str(path))
    return servers_raw


def first_remote_integration(
    mcp_servers: dict | None, a2a_servers: dict | None
) -> tuple[str, str] | None:
    """Return ("mcp"|"a2a", server_name) for the first network-backed
    integration in the given configs, or None when everything is local.

    Shared by the CLI network-policy resolution and Session validation so
    the classification of what needs the network lives in one place; the
    callers format their own error messages.
    """
    for name, cfg in sorted((mcp_servers or {}).items()):
        if "url" in cfg:
            return "mcp", name
    if a2a_servers:
        return "a2a", sorted(a2a_servers)[0]
    return None


def merge_mcp_configs(
    toml_servers: dict[str, dict] | None,
    json_servers: dict[str, dict] | None,
) -> dict[str, dict]:
    """Merge MCP server configs. TOML wins on name collision."""
    merged: dict[str, dict] = {}
    if json_servers:
        merged.update(json_servers)
    if toml_servers:
        merged.update(toml_servers)  # toml wins
    return merged


def merge_audit_patch_max_turns(
    global_audit: dict | None, project_audit: dict | None
) -> int | None:
    """Merge ``[audit] patch_max_turns`` with project taking precedence."""
    if project_audit and "patch_max_turns" in project_audit:
        return project_audit["patch_max_turns"]
    if global_audit and "patch_max_turns" in global_audit:
        return global_audit["patch_max_turns"]
    return None


def merge_audit_force_review(
    global_audit: dict | None,
    project_audit: dict | None,
) -> tuple[list[str], dict[str, str]]:
    """Merge ``[audit] force_review`` lists from global and project config.

    Returns ``(globs, sources)`` where ``sources[glob]`` is ``"global"`` or
    ``"project"``. Project entries take precedence on duplicate globs and
    override their origin tag.
    """
    tagged: list[tuple[str, str]] = []
    if global_audit:
        for g in global_audit.get("force_review", []):
            tagged.append((g, "global"))
    if project_audit:
        for g in project_audit.get("force_review", []):
            tagged = [(t, src) for t, src in tagged if t != g]
            tagged.append((g, "project"))
    return [g for g, _ in tagged], dict(tagged)


# --- A2A config helpers ---


_A2A_SERVER_FIELD_TYPES: dict[str, type | tuple[type, ...]] = {
    "url": str,
    "card_url": str,
    "auth_type": str,
    "auth_token": str,
    "timeout": (int, float),
}


def _validate_a2a_server_configs(servers: dict, source: str) -> None:
    """Validate structure and field types of A2A server configurations."""
    from .a2a_types import validate_server_name

    for name, cfg in servers.items():
        validate_server_name(name)
        if not isinstance(cfg, dict):
            raise ConfigError(f"{source}: a2a_servers.{name} must be a table")
        if "url" not in cfg:
            raise ConfigError(f"{source}: a2a_servers.{name} must have 'url'")

        prefix = f"{source}: a2a_servers.{name}"
        for field, expected in _A2A_SERVER_FIELD_TYPES.items():
            if field in cfg:
                _check_type(cfg[field], expected, f"{prefix}.{field}:")


def load_a2a_config(path: Path) -> dict[str, dict]:
    """Load A2A server configs from a TOML file.

    Expects [a2a_servers.*] tables. Returns a dict of name -> config.
    """
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: invalid TOML: {e}") from e
    except OSError as e:
        raise ConfigError(f"{path}: cannot read file: {e}")

    servers = data.get("a2a_servers", {})
    if not isinstance(servers, dict):
        raise ConfigError(f"{path}: 'a2a_servers' must be a table")

    _validate_a2a_server_configs(servers, str(path))
    return servers


# --- Serve skills validation ---


_SERVE_SKILL_KNOWN_KEYS = {"id", "name", "description", "examples", "tags"}


def _validate_serve_skills(skills: list, source: str) -> None:
    """Validate structure of serve_skills entries."""
    from .a2a_types import sanitize_skill_id

    seen_ids: set[str] = set()
    for i, skill in enumerate(skills):
        prefix = f"{source}: serve_skills[{i}]"
        if not isinstance(skill, dict):
            raise ConfigError(f"{prefix}: expected a table, got {type(skill).__name__}")

        # id is required
        if "id" not in skill:
            raise ConfigError(f"{prefix}: missing required key 'id'")

        skill_id = skill["id"]
        if not isinstance(skill_id, str):
            raise ConfigError(
                f"{prefix}.id: expected string, got {type(skill_id).__name__}"
            )

        # id must be stable under sanitization
        sanitized = sanitize_skill_id(skill_id)
        if sanitized != skill_id:
            raise ConfigError(
                f"{prefix}.id: {skill_id!r} is not a valid skill ID "
                f"(would be sanitized to {sanitized!r}). Use the sanitized form directly."
            )

        # id must be unique
        if skill_id in seen_ids:
            raise ConfigError(f"{prefix}.id: duplicate skill ID {skill_id!r}")
        seen_ids.add(skill_id)

        # Optional field types
        for key in ("name", "description"):
            if key in skill and not isinstance(skill[key], str):
                raise ConfigError(
                    f"{prefix}.{key}: expected string, got {type(skill[key]).__name__}"
                )

        for key in ("examples", "tags"):
            values = skill.get(key, [])
            if not isinstance(values, list):
                raise ConfigError(
                    f"{prefix}.{key}: expected list, got {type(values).__name__}"
                )
            for j, value in enumerate(values):
                if not isinstance(value, str):
                    raise ConfigError(
                        f"{prefix}.{key}[{j}]: expected string, "
                        f"got {type(value).__name__}"
                    )

        # Warn about unknown keys
        unknown = set(skill.keys()) - _SERVE_SKILL_KNOWN_KEYS
        if unknown:
            print(
                f"warning: {prefix}: unknown keys {unknown}",
                file=sys.stderr,
            )


# --- Public API ---


def _overlay_profile(pre_profile_baseline: dict | None, profile_body: dict) -> dict:
    """Overlay a profile body onto the pre-profile top-level config.

    Matches startup semantics: profiles that omit e.g. api_key inherit it
    from top-level config, not from the previous profile.
    """
    merged = dict(pre_profile_baseline or {})
    for k, v in profile_body.items():
        if k not in _PROFILE_METADATA_KEYS:
            merged[k] = v
    return merged


def check_routing_profiles(routing_profiles, profiles: dict) -> None:
    unknown = [
        name
        for name in routing_profiles or ()
        if not isinstance(name, str) or name not in profiles
    ]
    if unknown:
        known = ", ".join(profiles) or "(none defined)"
        raise ConfigError(
            f"routing_profiles: unknown profile(s) {unknown!r}. Known profiles: {known}"
        )


def load_config(base_dir: Path) -> dict:
    """Load and merge global + project config.

    Returns a flat dict with config-canonical keys. Only keys that were
    actually set in config files are included (no defaults injected).
    Validates types and mutual exclusions. Resolves relative paths
    against each config file's parent directory.

    The returned dict also contains ``config_dir`` (a ``Path``) pointing
    to the resolved global config directory (e.g. ``~/.config/swival``).
    """
    # Global config
    config_dir = global_config_dir()
    global_path = config_dir / "config.toml"
    global_config = _load_single(global_path, str(global_path))
    if global_config:
        _resolve_paths(global_config, global_path.parent, str(global_path))

    # Project config
    project_path = Path(base_dir).resolve() / "swival.toml"
    project_config = _load_single(project_path, str(project_path))
    if project_config:
        _check_api_key_in_git(project_config, project_path)
        _resolve_paths(project_config, project_path.parent, str(project_path))

    # Merge: project overrides global (shallow)
    # Handle nested tables separately before flat merge
    global_mcp = global_config.pop("mcp_servers", None)
    project_mcp = project_config.pop("mcp_servers", None)

    # Handle profiles separately (per-key merge within same-name profiles)
    global_profiles = global_config.pop("profiles", None)
    project_profiles = project_config.pop("profiles", None)
    global_active_profile = global_config.pop("active_profile", None)
    project_active_profile = project_config.pop("active_profile", None)

    # Handle audit section separately
    global_audit = global_config.pop("audit", None)
    project_audit = project_config.pop("audit", None)

    merged = {**global_config, **project_config}

    audit_globs, _ = merge_audit_force_review(global_audit, project_audit)
    audit_patch_max_turns = merge_audit_patch_max_turns(global_audit, project_audit)
    audit_merged = {}
    if audit_globs:
        audit_merged["force_review"] = audit_globs
    if audit_patch_max_turns is not None:
        audit_merged["patch_max_turns"] = audit_patch_max_turns
    if audit_merged:
        merged["audit"] = audit_merged

    mcp_servers = merge_mcp_configs(project_mcp, global_mcp)
    if mcp_servers:
        merged["mcp_servers"] = mcp_servers

    # Handle a2a_servers separately (merge by server name, not overwrite)
    global_a2a = global_config.pop("a2a_servers", None)
    project_a2a = project_config.pop("a2a_servers", None)
    a2a_merged: dict[str, dict] = {}
    if global_a2a:
        a2a_merged.update(global_a2a)
    if project_a2a:
        a2a_merged.update(project_a2a)  # project wins
    if a2a_merged:
        merged["a2a_servers"] = a2a_merged

    # Handle serve_skills separately (project replaces global wholesale)
    global_serve_skills = global_config.pop("serve_skills", None)
    project_serve_skills = project_config.pop("serve_skills", None)
    serve_skills = (
        project_serve_skills
        if project_serve_skills is not None
        else global_serve_skills
    )
    if serve_skills is not None:
        merged["serve_skills"] = serve_skills
    else:
        merged.pop("serve_skills", None)  # remove stale value from shallow merge

    # Handle encrypt_secrets_patterns separately (project replaces global wholesale)
    global_enc_pats = global_config.pop("encrypt_secrets_patterns", None)
    project_enc_pats = project_config.pop("encrypt_secrets_patterns", None)
    enc_pats = project_enc_pats if project_enc_pats is not None else global_enc_pats
    if enc_pats is not None:
        merged["encrypt_secrets_patterns"] = enc_pats
    else:
        merged.pop("encrypt_secrets_patterns", None)

    # Merge profiles: per-key merge within same-name profiles (project wins)
    profiles_merged: dict[str, dict] = {}
    if global_profiles:
        for name, body in global_profiles.items():
            profiles_merged[name] = dict(body)
    if project_profiles:
        for name, body in project_profiles.items():
            if name in profiles_merged:
                profiles_merged[name].update(body)
            else:
                profiles_merged[name] = dict(body)
    acp_profiles: dict[str, dict] = {}
    for name, body in list(profiles_merged.items()):
        if "acp_agent" in body:
            unsupported = sorted(set(body) - ACP_PROFILE_KEYS)
            if unsupported:
                raise ConfigError(
                    f"profiles.{name} starts an ACP agent, so it can't also set "
                    f"{', '.join(unsupported)} (after merging global and project config)"
                )
            acp_profiles[name] = profiles_merged.pop(name)
        elif "provider" not in body:
            raise ConfigError(
                f"profiles.{name}: 'provider' is required "
                f"(after merging global and project config)"
            )
        elif "acp_mode" in body:
            raise ConfigError(
                f"profiles.{name}: 'acp_mode' only works in a profile with 'acp_agent'"
            )
    if profiles_merged:
        merged["profiles"] = profiles_merged
    if acp_profiles:
        merged["acp_profiles"] = acp_profiles

    check_routing_profiles(merged.get("routing_profiles"), profiles_merged)

    # active_profile: project wins over global
    active_profile = project_active_profile or global_active_profile
    if active_profile is not None:
        if active_profile in acp_profiles:
            raise ConfigError(
                f"active_profile can't point to the ACP profile {active_profile!r}. "
                f"Start it with --profile {active_profile} instead."
            )
        merged["active_profile"] = active_profile
        if project_active_profile:
            merged["_active_profile_source"] = "via project config"
        else:
            merged["_active_profile_source"] = "via global config"

    # Re-validate mutual exclusion on merged result (could conflict across files)
    if merged.get("system_prompt") and merged.get("no_system_prompt"):
        raise ConfigError(
            "'system_prompt' and 'no_system_prompt' are mutually exclusive "
            "(set across global and project config)"
        )

    # Attach resolved config directory so callers don't re-derive it.
    merged["config_dir"] = config_dir

    return merged


def resolve_profile_config(args: argparse.Namespace, config: dict) -> str | None:
    """Resolve the active profile and overlay it onto *config* in place.

    Selection precedence: ``--profile`` CLI flag > project ``active_profile``
    > global ``active_profile``.

    Returns the profile name if one was activated, or None.
    Removes ``profiles``, ``active_profile``, and ``_active_profile_source``
    from *config* so downstream code sees only flat LLM keys.
    """
    profiles = config.pop("profiles", None) or {}
    cfg_active = config.pop("active_profile", None)
    config.pop("_active_profile_source", None)

    cli_profile = getattr(args, "profile", None)
    name = cli_profile or cfg_active

    if name is None:
        return None

    if name not in profiles:
        known = ", ".join(sorted(profiles)) if profiles else "(none defined)"
        raise ConfigError(
            f"profile {name!r} not found. Known profiles: {known}. "
            f"Use --list-profiles to see available profiles."
        )

    # Overlay profile values onto config (config values win only if not in profile)
    for key, value in profiles[name].items():
        config[key] = value

    return name


def apply_config_to_args(args: argparse.Namespace, config: dict) -> None:
    """Apply config values to argparse namespace where CLI didn't set a value.

    For each config key, maps to the argparse dest name and checks if
    the value is still _UNSET. If so, applies the config value. After
    processing all config keys, sweeps remaining _UNSET sentinels and
    replaces them with hardcoded defaults from _ARGPARSE_DEFAULTS.
    """
    # Dests that use None as sentinel (argparse append actions can't use _UNSET)
    _NONE_SENTINEL_DESTS = {
        "add_dir",
        "add_dir_ro",
        "skills_dir",
        "nono_allow_domain",
        "nono_credential",
    }

    def _is_unset(dest: str) -> bool:
        val = getattr(args, dest, _UNSET)
        if dest in _NONE_SENTINEL_DESTS:
            # None is the live argparse sentinel for append actions; _UNSET
            # only appears when the attribute is missing entirely (hand-built
            # namespaces), which also counts as unset.
            return val is None or val is _UNSET
        return val is _UNSET

    # Special handling for color: single config key controls mutual-exclusive pair
    if "color" in config:
        color_val = config["color"]
        if _is_unset("color") and _is_unset("no_color"):
            args.color = color_val
            args.no_color = not color_val

    # Special handling for encrypt_secrets: single config key controls mutual-exclusive pair
    if "encrypt_secrets" in config:
        enc_val = config["encrypt_secrets"]
        if _is_unset("encrypt_secrets") and _is_unset("no_encrypt_secrets"):
            args.encrypt_secrets = enc_val
            args.no_encrypt_secrets = not enc_val

    # Apply all other config keys
    skip_keys = {"color", "encrypt_secrets"}
    # These flags contradict a setting that has another name.
    if not _is_unset("no_subagents"):
        skip_keys.add("subagents")
    if not _is_unset("system_prompt"):
        skip_keys.add("no_system_prompt")
    for key, value in config.items():
        if key in skip_keys:
            continue

        dest = _CONFIG_TO_ARGPARSE.get(key, key)
        if _is_unset(dest):
            setattr(args, dest, value)

    # Sweep: replace remaining sentinels with hardcoded defaults
    for dest, default in _ARGPARSE_DEFAULTS.items():
        if _is_unset(dest):
            setattr(args, dest, default)


def args_to_session_kwargs(args, base_dir: str) -> dict:
    """Convert an argparse namespace to Session constructor kwargs.

    Handles the argparse-dest -> Session-kwarg mapping including boolean
    inversions (no_read_guard -> read_guard, etc.) and key renames
    (add_dir -> allowed_dirs). Filters None values so Session defaults apply.
    """
    # Argparse dest -> Session kwarg name (where they differ)
    _RENAME = {
        "add_dir": "allowed_dirs",
        "add_dir_ro": "allowed_dirs_ro",
    }
    # Argparse dests that map directly to Session kwargs
    _DIRECT = [
        "provider",
        "model",
        "api_key",
        "base_url",
        "max_turns",
        "max_output_tokens",
        "max_context_tokens",
        "max_output_lines",
        "max_output_kb",
        "temperature",
        "top_p",
        "seed",
        "files",
        "yolo",
        "commands",
        "system_prompt",
        "no_system_prompt",
        "no_instructions",
        "instructions_full",
        "no_skills",
        "network",
        "sandbox",
        "nono_profile",
        "nono_rollback",
        "nono_block_net",
        "nono_allow_domain",
        "nono_network_profile",
        "nono_credential",
        "nono_audit_integrity",
        "memory_full",
        "config_dir",
        "proactive_summaries",
        "extra_body",
        "reasoning_effort",
        "sanitize_thinking",
        "show_thinking",
        "prompt_cache",
        "cache",
        "cache_dir",
        "retries",
        "provider_timeout",
        "initial_tool_choice",
        "decision_model",
        "decision_base_url",
        "decision_api_key",
        "llm_filter",
        "encrypt_secrets_key",
        "encrypt_secrets_tweak",
        "encrypt_secrets_patterns",
        "lifecycle_command",
        "lifecycle_timeout",
        "lifecycle_fail_closed",
        "command_middleware",
        "trace_dir",
        "defer_mcp_schemas",
        "location",
        "web_search",
        "web_search_providers",
        "aws_profile",
        "user_agent",
    ]

    kwargs: dict = {"base_dir": base_dir}

    for dest in _DIRECT:
        val = getattr(args, dest, None)
        if val is not None:
            kwargs[dest] = val

    for dest, kwarg in _RENAME.items():
        val = getattr(args, dest, None) or []
        kwargs[kwarg] = val

    for dest, kwarg in _INVERT_BOOL_KEYS.items():
        val = getattr(args, dest, False)
        kwargs[kwarg] = not val

    # encrypt_secrets: resolve --encrypt-secrets / --no-encrypt-secrets pair
    if getattr(args, "encrypt_secrets", False):
        kwargs["encrypt_secrets"] = True
    elif getattr(args, "no_encrypt_secrets", False):
        kwargs["encrypt_secrets"] = False
    # Also check env var for key (used by reviewer subprocess)
    from .secrets import ENCRYPT_KEY_ENV

    env_key = os.environ.get(ENCRYPT_KEY_ENV)
    if env_key and "encrypt_secrets_key" not in kwargs:
        kwargs["encrypt_secrets_key"] = env_key
        if "encrypt_secrets" not in kwargs:
            kwargs["encrypt_secrets"] = True

    # subagents: resolve --subagents / --no-subagents pair
    _sa = getattr(args, "subagents", False)
    _no_sa = getattr(args, "no_subagents", False)
    if _sa is True:
        kwargs["subagents"] = True
    elif _no_sa is True:
        kwargs["subagents"] = False

    # metaskills policy: --no-metaskills or --metaskills=<policy>
    _no_ms = getattr(args, "no_metaskills", _UNSET)
    _ms_policy = getattr(args, "metaskills", _UNSET)
    if _no_ms is not _UNSET and _no_ms:
        kwargs["metaskills"] = "off"
    elif _ms_policy is not _UNSET and _ms_policy is not None:
        kwargs["metaskills"] = _ms_policy

    # skills_dir uses None as sentinel for "not set"
    skills_dir = getattr(args, "skills_dir", None)
    if skills_dir is not None:
        kwargs["skills_dir"] = skills_dir

    # verbose is derived from quiet (already handled by _INVERT_BOOL_KEYS)
    # but args.verbose may have been set directly
    if hasattr(args, "verbose") and "verbose" not in kwargs:
        kwargs["verbose"] = args.verbose

    gcp_project = getattr(args, "gcp_project", None)
    if gcp_project is not None:
        kwargs["project"] = gcp_project

    # The settings above already include the active profile, so Session only
    # gets its name, and only when no CLI flag changed the model.
    profiles = getattr(args, "_all_profiles", None)
    if profiles:
        kwargs["profiles"] = profiles
        kwargs["profile_baseline"] = getattr(args, "_pre_profile_baseline", None) or {}
        active = getattr(args, "_active_profile", None)
        if active and not getattr(args, "_model_from_cli", False):
            kwargs["active_profile"] = active
    # Choosing the model on the command line turns routing off for the run.
    if getattr(args, "model_routing", False) is True and not getattr(
        args, "_llm_from_cli", False
    ):
        kwargs["model_routing"] = True
        routing_profiles = getattr(args, "routing_profiles", None)
        if routing_profiles is not None:
            kwargs["routing_profiles"] = routing_profiles

    return kwargs


def config_to_session_kwargs(config: dict) -> dict:
    """Convert config dict to Session constructor kwargs.

    Translates config-canonical keys to Session's naming conventions:
    no_read_guard -> read_guard (inverted), no_history -> history (inverted),
    quiet -> verbose (inverted). Drops keys that aren't Session concerns
    (color, reviewer).
    """
    kwargs = {}
    profiles = config.get("profiles")
    active = config.get("active_profile")
    if profiles and active in profiles:
        # Apply the active profile over the top-level settings, as the command
        # line does, and keep those settings as what profiles inherit.
        kwargs["profile_baseline"] = {
            key: config[key]
            for key in PROFILE_KEYS - _PROFILE_METADATA_KEYS
            if key in config
        }
        config = _overlay_profile(config, profiles[active])
    _DROP_KEYS = {
        "color",
        "reviewer",
        "self_review",
        "review_prompt",
        "objective",
        "verify",
        "max_review_rounds",
        "no_mcp",
        "mcp_config",
        "no_a2a",
        "a2a_config",
        "serve_name",
        "serve_description",
        "serve_skills",
        "approved_buckets",
        "oneshot_commands",
        "audit",
        "acp_profiles",
        "_active_profile_source",
    }
    for key, value in config.items():
        if key in _DROP_KEYS:
            continue
        if key in _INVERT_BOOL_KEYS:
            kwargs[_INVERT_BOOL_KEYS[key]] = not value
        else:
            kwargs[key] = value

    return kwargs


_NESTED_KEYS = frozenset(
    {
        "profiles",
        "mcp_servers",
        "a2a_servers",
        "serve_skills",
        "encrypt_secrets_patterns",
    }
)

_KNOWN_SPECIAL_KEYS = _NESTED_KEYS | {"active_profile", "_active_profile_source"}


def _toml_escape(s: str) -> str:
    """Escape a string for TOML double-quoted values."""
    return json.dumps(s, ensure_ascii=False)[1:-1].replace("\x7f", "\\u007f")


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else f'"{_toml_escape(key)}"'


def _toml_format(val) -> str:
    """Format a Python value as a TOML literal."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return str(val)
    if isinstance(val, list):
        items = ", ".join(_toml_format(v) for v in val)
        return f"[{items}]"
    if isinstance(val, dict):
        pairs = ", ".join(f"{_toml_key(k)} = {_toml_format(v)}" for k, v in val.items())
        return f"{{ {pairs} }}"
    return f'"{_toml_escape(str(val))}"'


_COMMENTED_KV_RE = re.compile(r"^# (\w+)\s*=\s*")


def _uncomment_line(line: str, key: str, value) -> str:
    """Replace a commented template line with the user's existing value."""
    value_str = _toml_format(value)
    after_eq = line.split("=", 1)[1] if "=" in line else ""
    parts = after_eq.split("#", 1)
    if len(parts) == 2 and parts[1].strip():
        return f"{key} = {value_str}  # {parts[1].strip()}"
    return f"{key} = {value_str}"


def _extract_raw_tables(raw: str, keys_present: set[str]) -> tuple[str, set[str]]:
    """Extract nested table blocks from raw TOML text for the given root keys.

    Also returns which keys appeared as table headers; keys written inline
    have none and must be regenerated by the caller.
    """
    collected: list[str] = []
    current_root: str | None = None
    current_block: list[str] = []
    found_roots: set[str] = set()

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("[[") and stripped.endswith("]]"):
            root = stripped[2:-2].strip().split(".")[0]
        elif stripped.startswith("[") and stripped.endswith("]"):
            root = stripped[1:-1].strip().split(".")[0]
        else:
            root = None

        if root is not None:
            if current_root is not None and current_block:
                collected.append("\n".join(current_block))
            if root in _NESTED_KEYS and root in keys_present:
                found_roots.add(root)
                current_root = root
                current_block = [line]
            else:
                current_root = None
                current_block = []
            continue

        if current_root is not None:
            current_block.append(line)

    if current_root is not None and current_block:
        collected.append("\n".join(current_block))

    return "\n\n".join(collected), found_roots


def generate_config(
    project: bool = False,
    existing: dict | None = None,
    existing_raw: str | None = None,
) -> str:
    """Return a config template string.

    If *existing* is provided, matching keys are emitted uncommented with the
    user's actual values.  Nested tables are extracted verbatim from
    *existing_raw* and appended after all scalar keys.
    """
    template_lines = [
        "# Swival configuration file",
        f"# {'Project' if project else 'Global'} config — "
        f"{'<project>/swival.toml' if project else '~/.config/swival/config.toml'}",
        "#",
        "# CLI flags override these values. Only uncomment what you need.",
        "",
        "# --- Provider / model ---",
        '# provider = "lmstudio"          # "lmstudio" | "llamacpp" | "huggingface" | "openrouter" | "generic" | "applefm" | "google" | "geap" | "chatgpt" | "anthropic" | "bedrock" | "command"',
        '# model = "qwen/qwen3-coder-next"',
        '# api_key = "sk-or-..."            # prefer env vars; this is a fallback',
        '# base_url = "https://..."         # server URL; for bedrock: region name or endpoint URL',
        '# aws_profile = "bedrock"          # AWS profile name for bedrock provider (from ~/.aws/config)',
        '# project = "my-gcp-project"       # Google Cloud project ID for geap provider',
        '# location = "us-central1"         # Google Cloud location for geap provider',
        "",
        "# --- Decision model (decide tool, model routing) ---",
        '# decision_model = "typesafe/jev-latest"     # or a model name served at decision_base_url',
        '# decision_base_url = "http://127.0.0.1:8000/v1"',
        '# decision_api_key = "..."         # optional; prefer the provider env var',
        "# model_routing = false            # route each task to the best described profile",
        '# routing_profiles = ["local", "gpt"]  # with routing, only these run tasks unless picked by hand',
        "",
        "# --- Generation parameters ---",
        "# max_output_tokens = 32768",
        "# max_context_tokens = 131072",
        "# temperature = 0.7",
        "# top_p = 0.9",
        "# seed = 42",
        "# extra_body = { chat_template_kwargs = { enable_thinking = false } }",
        '# reasoning_effort = "medium"     # "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "default"',
        "# sanitize_thinking = true        # strip leaked <think> tags from assistant responses (default: off)",
        "# show_thinking = true            # keep streamed thinking in scrollback after the answer (default: off)",
        "",
        "# --- Agent behaviour ---",
        "# max_turns = 250                # default: 200 in the REPL, 250 otherwise",
        "# max_output_lines = 2000         # default line count for file reads",
        "# max_output_kb = 50              # tool output size cap in KB (reads, grep, listings, outline, fetch)",
        "# retries = 5                     # max attempts per provider call (1 = no retry)",
        "# provider_timeout = 900          # provider request timeout in seconds",
        '# initial_tool_choice = "auto"    # "auto" | "required" for the first request',
        '# system_prompt = "You are a helpful assistant."',
        "# no_system_prompt = false",
        "",
        "# --- Sandbox / security ---",
        '# network = "full"                # "full" | "provider-only" (agent commands cannot reach the network) | "none" (air-gapped, command provider only)',
        "# web_search = true               # web_search tool; queries go to third-party search providers",
        '# web_search_providers = ["parallel", "keenable", "exa", "tavily"]  # providers web_search may use',
        '# sandbox = "builtin"             # "builtin" | "nono"',
        '# nono options apply when sandbox is "nono" (requires the nono binary):',
        '# nono_profile = "claude-code"    # named nono profile',
        "# nono_rollback = false           # enable atomic rollback snapshots",
        "# nono_block_net = false          # block all outbound network",
        '# nono_allow_domain = ["api.openai.com"]  # proxy allowlist (repeatable)',
        '# nono_network_profile = "developer"      # preset domain group',
        '# nono_credential = ["anthropic"]         # inject credentials via proxy (repeatable)',
        "# nono_audit_integrity = false    # filesystem-state hashing in the audit log",
        '# files = "some"                  # "some" (default, workspace) | "all" (unrestricted) | "none" (.swival/ only)',
        '# commands = "all"                # "all" (default) | "none" | "ask" | ["ls", "git", "python3"]',
        "# yolo = false                    # shorthand for files = all + commands = all",
        '# allowed_dirs = ["../shared-lib", "/data/assets"]',
        '# allowed_dirs_ro = ["/reference/docs", "~/datasets"]',
        "# no_read_guard = false",
        "",
        "# --- Features ---",
        "# no_instructions = false",
        "# instructions_full = false      # load all instruction files whatever their size",
        "#   An explicit --no-instructions wins over an inherited full-loading setting;",
        "#   reject contradictory explicit CLI flags.",
        "# no_skills = false",
        "# Global skills are auto-discovered from:",
        "#   $XDG_CONFIG_HOME/swival/skills/ (defaults to ~/.config/swival/skills/)",
        "#   ~/.agents/skills/",
        "# Additional skills directories (override global skills of the same name):",
        '# skills_dir = ["../my-skills"]',
        "# no_history = false",
        "# no_memory = false",
        "# memory_full = false             # inject entire MEMORY.md instead of smart BM25-budgeted excerpts",
        "# no_continue = false",
        "# subagents = false               # enable parallel subagent support (spawn_subagent / check_subagents)",
        "# proactive_summaries = false     # auto-summarize context to prevent overflow on long runs (mainly for models with a small context window)",
        "",
        "# --- UI ---",
        "# color = true       # true = force color, false = force no-color, absent = auto",
        "# quiet = false",
        "",
        "# --- Cache ---",
        "# cache = false                   # enable LLM response caching (.swival/cache.db)",
        '# cache_dir = ".swival"           # custom cache database directory',
        "# prompt_cache = true             # provider-side prompt caching (disable with false)",
        "",
        "# --- MCP ---",
        "# no_mcp = false",
        "# defer_mcp_schemas = true       # send large MCP catalogs as names; the model loads schemas with tool_search",
        "",
        "# --- Profiles ---",
        "# Named LLM profiles for quick switching with --profile NAME.",
        "# Set active_profile to use one by default.",
        "#",
        '# active_profile = "fast-local"',
        "",
        "# --- External ---",
        "# max_review_rounds = 15",
        '# llm_filter = "./filter.py"    # outbound message filter script (stdin/stdout JSON)',
        '# reviewer = "./review.sh"',
        "# self_review = false              # review answers with the session's own model",
        '# review_prompt = "Focus on correctness"',
        '# objective = "objective.md"',
        '# verify = "verification/working.md"',
        "",
        "# --- Lifecycle hooks ---",
        '# lifecycle_command = "./scripts/swival-sync"  # command invoked as: <command> startup|exit|task_done <base_dir>',
        "# lifecycle_timeout = 300           # seconds before hook is killed",
        "# lifecycle_fail_closed = false     # true = abort run on hook failure",
        "# no_lifecycle = false              # disable hooks entirely",
        "",
        "# --- Secret encryption ---",
        "# encrypt_secrets = false         # encrypt credential tokens before sending to LLM provider",
        '# encrypt_secrets_key = "hex..."  # optional persistent 32-byte key (hex-encoded)',
        "",
        "# --- A2A serve ---",
        '# serve_name = "My Agent"',
        '# serve_description = "What this agent does"',
        '# serve_skills = [{id = "ask", name = "Ask", description = "Send a question"}]',
        "",
        "# --- Profile examples ---",
        "# A description tells model routing what the profile is good at.",
        "#",
        "# [profiles.fast-local]",
        '# provider = "lmstudio"',
        '# model = "qwen3-coder-next"',
        '# description = "Small local model. Free and fast, weak at reasoning. Use for trivial edits and short questions."',
        "#",
        "# [profiles.gpt5]",
        '# provider = "chatgpt"',
        '# model = "gpt-5.5"',
        '# reasoning_effort = "high"',
        "",
        "# --- MCP server examples ---",
        "# [mcp_servers.brave-search]",
        '# command = "npx"',
        '# args = ["-y", "@modelcontextprotocol/server-brave-search"]',
        '# env = { BRAVE_API_KEY = "your-key-here" }',
        "",
        "# [mcp_servers.remote-api]",
        '# url = "https://api.example.com/mcp"',
        '# headers = { Authorization = "Bearer token123" }',
        "",
    ]

    lines: list[str] = []
    emitted_keys: set[str] = set()
    in_example_section = False
    for tl in template_lines:
        if tl.startswith("# --- ") and "examples" in tl.lower():
            in_example_section = True
        elif tl.startswith("# --- "):
            in_example_section = False
        if existing is not None and not in_example_section:
            m = _COMMENTED_KV_RE.match(tl)
            if m:
                key = m.group(1)
                if key in existing and key not in _NESTED_KEYS:
                    lines.append(_uncomment_line(tl, key, existing[key]))
                    emitted_keys.add(key)
                    continue
        lines.append(tl)

    if existing is not None:
        remaining = [
            k
            for k in existing
            if k not in emitted_keys
            and k not in _KNOWN_SPECIAL_KEYS
            and not k.startswith("_")
        ]
        if remaining:
            lines.append("# --- Other settings ---")
            for k in remaining:
                lines.append(f"{_toml_key(k)} = {_toml_format(existing[k])}")
            lines.append("")

        keys_present = set(existing) & _NESTED_KEYS
        if keys_present:
            raw_tables, found_roots = _extract_raw_tables(
                existing_raw or "", keys_present
            )
            try:
                preserved = tomllib.loads(raw_tables)
            except tomllib.TOMLDecodeError:
                preserved = None
            if preserved != {k: existing[k] for k in found_roots}:
                raw_tables, found_roots = "", set()
            inline_keys = sorted(keys_present - found_roots)
            if inline_keys:
                for k in inline_keys:
                    lines.append(f"{k} = {_toml_format(existing[k])}")
                lines.append("")
            if raw_tables:
                lines.append(raw_tables)
                lines.append("")

    return "\n".join(lines)
