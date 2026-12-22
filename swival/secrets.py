"""Transparent secret encryption/decryption for LLM message boundaries.

Encrypts recognized credential tokens (API keys, PATs, etc.) before messages
leave the machine, and decrypts them when the LLM references them in responses.
The LLM provider sees format-preserving fakes; tool dispatch and local storage
see real values.
"""

import copy
import json
import os
import re
import threading
from contextlib import contextmanager
from typing import Any

from fast_cipher.tokens import TokenEncryptor, scan
from fast_cipher.tokens.alphabets import ALPHANUMERIC, BASE64URL, Alphabet
from fast_cipher.tokens.registry import BUILTIN_PATTERNS
from fast_cipher.tokens.types import SimpleTokenPattern

from .report import ConfigError

ENCRYPT_KEY_ENV = "SWIVAL_ENCRYPT_KEY"

_JSON_STRING = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"')
_SURROGATE = re.compile("[\ud800-\udfff]")
_REGEX_ATOM = re.compile(r"\[\^?\]?(?:\\.|[^\]\\])*\]|\\.|[^\\]", re.DOTALL)


def _accepts(body_regex: str, char: str) -> bool:
    for atom in _REGEX_ATOM.findall(body_regex):
        try:
            if re.fullmatch(atom, char, re.ASCII):
                return True
        except re.error:
            continue  # a lone quantifier or parenthesis
    return False


def _body_alphabet(body_regex: str) -> Alphabet:
    """Letters and digits, plus "-" and "_" if the regex accepts them.

    Without them, we would miss tokens that contain a separator.
    If we always added them, we would miss tokens that are followed by one.
    """
    separators = "".join(sep for sep in "-_" if _accepts(body_regex, sep))
    if not separators:
        return ALPHANUMERIC
    if separators == "-_":
        return BASE64URL
    return Alphabet(f"alphanumeric{separators}", ALPHANUMERIC.chars + separators)


def build_token_patterns(extra_patterns: list | None) -> list[SimpleTokenPattern]:
    """Turn ``encrypt_secrets_patterns`` config entries into token patterns."""
    patterns = []
    for pat in extra_patterns or ():
        pat = dict(pat)
        pat.setdefault("min_body_length", len(pat.get("prefix", "")) + 8)
        alphabets = [pat.pop("body_alphabet", None)]
        if alphabets == [None]:
            # Even if the regex accepts a separator, it may only follow the token.
            widest = _body_alphabet(str(pat.get("body_regex", "")))
            alphabets = [widest]
            if widest is not ALPHANUMERIC:
                alphabets.append(ALPHANUMERIC)
        try:
            patterns.extend(
                SimpleTokenPattern(**pat, body_alphabet=alphabet)
                for alphabet in alphabets
            )
        except TypeError as exc:
            raise ConfigError(
                f"invalid encrypt_secrets_patterns entry {pat.get('name')!r}: {exc}"
            ) from exc
        except re.error as exc:
            raise ConfigError(
                f"encrypt_secrets_patterns entry {pat.get('name')!r}: "
                f"body_regex is not a valid regular expression: {exc}"
            ) from exc
    return patterns


def contains_secret(text: str, extra_patterns: list | tuple = ()) -> bool:
    """Tell whether *text* holds a token that SecretShield would encrypt.

    Works whether or not encryption is enabled.
    *extra_patterns* come from `build_token_patterns`.
    """
    patterns = [*extra_patterns, *BUILTIN_PATTERNS]
    return bool(scan(text, patterns, patterns))


class SecretShield:
    """Encrypt secrets outbound, decrypt inbound.  Provenance-checked."""

    def __init__(
        self,
        *,
        key: bytes | None = None,
        tweak: bytes | None = None,
        extra_patterns: list | None = None,
    ):
        if key is None:
            key = os.urandom(32)

        try:
            self._encryptor = TokenEncryptor(key, tweak=tweak)
        except ValueError as exc:
            raise ConfigError(
                "encrypt_secrets_key must be 32, 48 or 64 hex digits "
                f"(16, 24 or 32 bytes), but this one is {len(key)} bytes long"
            ) from exc
        self._registry: dict[str, str] = {}  # ciphertext -> plaintext
        self._lock = threading.Lock()
        self._destroyed = False

        for pattern in build_token_patterns(extra_patterns):
            self._encryptor.register(pattern)

    @classmethod
    def from_config(
        cls,
        *,
        key_hex: str | None = None,
        tweak_str: str | None = None,
        extra_patterns: list | None = None,
    ) -> "SecretShield":
        """Construct from string config values (hex key, UTF-8 tweak)."""
        try:
            key = bytes.fromhex(key_hex) if key_hex else None
        except ValueError as exc:
            raise ConfigError(f"encrypt_secrets_key is not valid hex: {exc}") from exc
        tweak = tweak_str.encode("utf-8") if tweak_str else None
        return cls(key=key, tweak=tweak, extra_patterns=extra_patterns)

    # --- Outbound (before LLM) ---

    def encrypt_messages(self, messages: list[dict]) -> list[dict]:
        """Deep-copy messages and encrypt allowlisted fields.

        Populates the internal registry with new ciphertext->plaintext pairs.
        Returns the encrypted copy; the original list is not modified.
        """
        if self._destroyed:
            raise ConfigError("SecretShield has been destroyed")

        encrypted = copy.deepcopy(messages)
        for msg in encrypted:
            role = msg.get("role", "")
            if role in ("system", "user", "tool", "assistant"):
                self._encrypt_content(msg)
            if role == "assistant":
                self._encrypt_tool_calls(msg)
        return encrypted

    def _encrypt_content(self, msg: dict) -> None:
        content = msg.get("content")
        if content is None:
            return

        if isinstance(content, str):
            msg["content"] = self._encrypt_and_record(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text = part.get("text")
                    if isinstance(text, str):
                        part["text"] = self._encrypt_and_record(text)

    def _encrypt_tool_calls(self, msg: dict) -> None:
        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            return

        for tc in tool_calls:
            func = tc.get("function") if isinstance(tc, dict) else None
            if func is None:
                continue
            args_str = func.get("arguments")
            if isinstance(args_str, str):
                func["arguments"] = self._encrypt_json(args_str)

    def _encrypt_json(self, text: str) -> str:
        """Encrypt the secrets in the strings of a JSON document.

        In the raw text, the "n" of a "\\n" would look like the start of the secret that follows it.
        """
        try:
            json.loads(text)
        except (ValueError, RecursionError):
            return self._encrypt_and_record(text)

        def encrypt_string(match: re.Match[str]) -> str:
            literal = match[0]
            value = json.loads(literal)
            encrypted = self.encrypt_obj(value)
            if encrypted == value:
                return literal
            # Half an emoji can't be sent as UTF-8, so it must stay escaped.
            escape = literal.isascii() or _SURROGATE.search(encrypted) is not None
            return json.dumps(encrypted, ensure_ascii=escape)

        return _JSON_STRING.sub(encrypt_string, text)

    def _encrypt_and_record(self, text: str) -> str:
        if not text:
            return text
        encrypted, mappings = self._encryptor.encrypt(text)
        with self._lock:
            for m in mappings:
                self._registry[m.ciphertext] = m.plaintext
        return encrypted

    # --- Inbound (after LLM) ---

    def encrypt_text(self, text: str) -> str:
        """Encrypt a single string."""
        if self._destroyed:
            raise ConfigError("SecretShield has been destroyed")
        if not text:
            return text
        return self._encrypt_and_record(text)

    def encrypt_obj(self, obj: Any) -> Any:
        """Recursively encrypt all string values in a JSON-serializable structure."""
        if isinstance(obj, str):
            return self.encrypt_text(obj)
        if isinstance(obj, dict):
            return {k: self.encrypt_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.encrypt_obj(v) for v in obj]
        return obj

    @classmethod
    @contextmanager
    def ensure(cls, shield: "SecretShield | None"):
        """Yield shield if provided, else create and destroy an ephemeral one."""
        if shield is not None:
            yield shield
            return
        s = cls()
        try:
            yield s
        finally:
            s.destroy()

    def reverse_known(self, text: str) -> str:
        """Replace only ciphertext tokens that we actually emitted.

        Operates on raw strings (no JSON parsing). Model-invented
        token-shaped strings pass through untouched.
        """
        if self._destroyed or not self._registry:
            return text

        with self._lock:
            snapshot = dict(self._registry)
        for ciphertext, plaintext in snapshot.items():
            text = text.replace(ciphertext, plaintext)

        return text

    # --- Lifecycle ---

    def destroy(self) -> None:
        """Zeroize key material and clear the registry."""
        if self._destroyed:
            return
        try:
            self._encryptor.destroy()
        except Exception:
            pass
        self._registry.clear()
        self._encryptor = None  # type: ignore[assignment]
        self._destroyed = True

    @property
    def destroyed(self) -> bool:
        return self._destroyed
