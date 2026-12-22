"""Tests for vision/image support."""

import base64
import copy
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest

from swival import agent, fmt
from swival._msg import _msg_content
from swival.agent import (
    SYNTHETIC_USER_PREFIXES,
    _IMAGE_SYNTHETIC_PREFIX,
    _IMAGE_TOKEN_ESTIMATE,
    _image_pending,
    _is_vision_capability_rejection,
    _is_vision_rejection,
    _model_supports_vision,
    _replace_last_image_message,
    _resolve_model_str,
    _strip_image_content,
    compact_messages,
    estimate_tokens,
    is_pinned,
)
from swival._msg import _has_image_content
from swival.report import AgentError
from swival.tools import (
    IMAGE_EXTENSIONS,
    MAX_IMAGE_BYTES,
    _view_image,
    dispatch,
)
from tests.conftest import (
    PROMPT_REJECTION,
    build_loop_kwargs,
    make_message,
    policy_violation,
)


@pytest.fixture(autouse=True)
def _init_fmt():
    fmt.init(color=False, no_color=False)


def _make_1x1_png():
    """Create a minimal valid 1x1 PNG image."""
    # Minimal PNG: signature + IHDR + IDAT + IEND
    import zlib

    sig = b"\x89PNG\r\n\x1a\n"

    def _chunk(ctype, data):
        c = ctype + data
        crc = struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + c + crc

    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    raw = zlib.compress(b"\x00\x00\x00\x00")
    idat = _chunk(b"IDAT", raw)
    iend = _chunk(b"IEND", b"")
    return sig + ihdr + idat + iend


@pytest.fixture
def png_file(tmp_path):
    """Create a 1x1 PNG file in tmp_path."""
    p = tmp_path / "test.png"
    p.write_bytes(_make_1x1_png())
    return p


# ---------------------------------------------------------------------------
# _view_image tests
# ---------------------------------------------------------------------------


class TestViewImage:
    def test_basic_load(self, tmp_path, png_file):
        stash = []
        result = _view_image(str(png_file), str(tmp_path), image_stash=stash)
        assert "Image loaded" in result
        assert "test.png" in result
        assert len(stash) == 1
        assert stash[0]["data_url"].startswith("data:image/png;base64,")
        assert stash[0]["question"] == ""
        assert stash[0]["path"] == str(png_file)

    def test_with_question(self, tmp_path, png_file):
        stash = []
        result = _view_image(
            str(png_file),
            str(tmp_path),
            image_stash=stash,
            question="What is in this image?",
        )
        assert "Image loaded" in result
        assert stash[0]["question"] == "What is in this image?"

    def test_file_not_found(self, tmp_path):
        stash = []
        result = _view_image(
            str(tmp_path / "nope.png"), str(tmp_path), image_stash=stash
        )
        assert result.startswith("error:")
        assert "not found" in result
        assert len(stash) == 0

    def test_directory_rejected(self, tmp_path):
        stash = []
        result = _view_image(str(tmp_path), str(tmp_path), image_stash=stash)
        assert result.startswith("error:")
        assert "directory" in result

    def test_unsupported_extension(self, tmp_path):
        f = tmp_path / "test.tiff"
        f.write_bytes(b"\x00\x00")
        stash = []
        result = _view_image(str(f), str(tmp_path), image_stash=stash)
        assert result.startswith("error:")
        assert "unsupported" in result.lower()

    def test_empty_file(self, tmp_path):
        f = tmp_path / "empty.png"
        f.write_bytes(b"")
        stash = []
        result = _view_image(str(f), str(tmp_path), image_stash=stash)
        assert result.startswith("error:")
        assert "empty" in result

    def test_file_too_large(self, tmp_path):
        f = tmp_path / "big.png"
        # Write just enough to trigger the size check (use a sparse approach)
        f.write_bytes(b"\x89PNG" + b"\x00" * (MAX_IMAGE_BYTES + 1))
        stash = []
        result = _view_image(str(f), str(tmp_path), image_stash=stash)
        assert result.startswith("error:")
        assert "too large" in result

    def test_base64_correctness(self, tmp_path, png_file):
        stash = []
        _view_image(str(png_file), str(tmp_path), image_stash=stash)
        data_url = stash[0]["data_url"]
        assert data_url.startswith("data:image/png;base64,")
        b64_part = data_url.split(",", 1)[1]
        decoded = base64.b64decode(b64_part)
        assert decoded == png_file.read_bytes()

    def test_supported_extensions(self, tmp_path):
        """All IMAGE_EXTENSIONS should be accepted (when file exists)."""
        for ext in IMAGE_EXTENSIONS:
            f = tmp_path / f"test{ext}"
            f.write_bytes(_make_1x1_png())  # content doesn't matter for ext check
            stash = []
            result = _view_image(str(f), str(tmp_path), image_stash=stash)
            assert not result.startswith("error:"), f"Failed for {ext}: {result}"

    def test_path_outside_base_dir(self, tmp_path):
        """Paths outside base_dir should be rejected."""
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(_make_1x1_png())
            outside = f.name
        try:
            stash = []
            result = _view_image(outside, str(tmp_path), image_stash=stash)
            assert result.startswith("error:")
        finally:
            Path(outside).unlink()


# ---------------------------------------------------------------------------
# dispatch routing tests
# ---------------------------------------------------------------------------


class TestDispatchViewImage:
    def test_dispatch_routes_to_view_image(self, tmp_path, png_file):
        stash = []
        result = dispatch(
            "view_image",
            {"image_path": str(png_file)},
            str(tmp_path),
            image_stash=stash,
        )
        assert "Image loaded" in result
        assert len(stash) == 1

    def test_dispatch_no_stash(self, tmp_path, png_file):
        result = dispatch(
            "view_image",
            {"image_path": str(png_file)},
            str(tmp_path),
        )
        assert result.startswith("error:")
        assert "not available" in result


# ---------------------------------------------------------------------------
# _msg_content with list content
# ---------------------------------------------------------------------------


class TestMsgContentList:
    def test_string_content(self):
        assert _msg_content({"role": "user", "content": "hello"}) == "hello"

    def test_list_content_text_only(self):
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
            ],
        }
        assert _msg_content(msg) == "What is this?"

    def test_list_content_with_image(self):
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "[image] Describe"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,abc"},
                },
            ],
        }
        assert _msg_content(msg) == "[image] Describe"

    def test_empty_list(self):
        msg = {"role": "user", "content": []}
        assert _msg_content(msg) == ""

    def test_none_content(self):
        msg = {"role": "user", "content": None}
        assert _msg_content(msg) == ""


# ---------------------------------------------------------------------------
# Image injection tests
# ---------------------------------------------------------------------------


class TestImageInjection:
    def test_synthetic_prefix_in_prefixes(self):
        assert "[image]" in SYNTHETIC_USER_PREFIXES

    def test_image_synthetic_prefix_value(self):
        assert _IMAGE_SYNTHETIC_PREFIX == "[image]"


# ---------------------------------------------------------------------------
# is_pinned with image turns
# ---------------------------------------------------------------------------


class TestIsPinnedImage:
    def test_normal_user_turn_pinned(self):
        turn = [{"role": "user", "content": "Hello"}]
        assert is_pinned(turn) is True

    def test_image_user_turn_not_pinned(self):
        turn = [{"role": "user", "content": "[image] Describe this"}]
        assert is_pinned(turn) is False

    def test_image_multimodal_not_pinned(self):
        turn = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "[image] Describe"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            }
        ]
        assert is_pinned(turn) is False

    def test_assistant_turn_not_pinned(self):
        turn = [{"role": "assistant", "content": "Sure"}]
        assert is_pinned(turn) is False


# ---------------------------------------------------------------------------
# Compaction with image messages
# ---------------------------------------------------------------------------


class TestOverflowAfterImageInjection:
    """Verify that context overflow right after image injection produces
    an explanatory fallback, not a silent strip."""

    def _make_messages_with_image(self):
        return [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Describe this image"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "tc1",
                        "type": "function",
                        "function": {
                            "name": "view_image",
                            "arguments": '{"image_path": "test.png"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tc1",
                "content": "Image loaded: test.png (1 KB). The image has been attached.",
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "[image] Describe and analyze the attached image(s).",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "A" * 5000},
                    },
                ],
            },
        ]

    def test_pending_image_replaced_before_compaction(self):
        """The overflow path replaces an unanswered image with an explanatory
        fallback BEFORE compaction strips it silently."""
        messages = self._make_messages_with_image()

        assert _image_pending(messages)
        _replace_last_image_message(
            messages,
            _IMAGE_SYNTHETIC_PREFIX
            + " The image was dropped during context compaction "
            "and could not be analyzed. Inform the user that the "
            "image could not be processed due to context limits.",
        )
        assert not _image_pending(messages)

        # Now compact — should not have any list content left
        result = compact_messages(messages)
        for msg in result:
            content = msg.get("content", "")
            assert not isinstance(content, list), "List content survived"

        # Find the replacement message
        fallback = [
            m
            for m in result
            if isinstance(m.get("content"), str)
            and "dropped during context compaction" in m["content"]
        ]
        assert len(fallback) == 1
        assert fallback[0]["content"].startswith(_IMAGE_SYNTHETIC_PREFIX)

    def test_processed_image_strips_silently(self):
        """An image the model already processed is stripped by compaction as
        a plain cleanup, with no explanatory fallback."""
        messages = self._make_messages_with_image()
        result = compact_messages(messages)
        # Should strip image data but not add the explanatory fallback
        for msg in result:
            content = msg.get("content", "")
            if isinstance(content, str) and "[image]" in content:
                assert "image data removed during compaction" in content
                assert "dropped during context compaction" not in content


class TestProactiveCompactionKeepsNewImage:
    def _requests(self, tmp_path, history):
        from tests.conftest import build_loop_kwargs, make_message

        seen = []

        def fake_call_llm(base_url, model, messages, *args, **kwargs):
            seen.append([m for m in messages if isinstance(m.get("content"), list)])
            return make_message(content="done"), "stop"

        kwargs = build_loop_kwargs(tmp_path) | {
            "context_length": 16000,
            "max_output_tokens": 1000,
        }
        with patch("swival.agent.call_llm", side_effect=fake_call_llm):
            agent.run_agent_loop(history, [], **kwargs)
        return seen

    def _image(self):
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,A"}},
            ],
        }

    def test_new_image_reaches_the_model(self, tmp_path):
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "word " * 12000},
            {"role": "assistant", "content": "ok"},
            self._image(),
        ]
        assert [len(images) for images in self._requests(tmp_path, history)] == [1]

    def test_image_already_answered_is_still_removed(self, tmp_path):
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "word " * 12000},
            self._image(),
            {"role": "assistant", "content": "a cat"},
            {"role": "user", "content": "thanks"},
        ]
        assert [len(images) for images in self._requests(tmp_path, history)] == [0]


class TestCompactionImageStripping:
    def test_strip_image_content(self):
        messages = [
            {"role": "user", "content": "describe"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "[image] What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            },
            {"role": "assistant", "content": "It's a cat."},
        ]
        _strip_image_content(messages, note=" [image data removed during compaction]")
        # Image message should be flattened to text
        assert isinstance(messages[1]["content"], str)
        assert "[image] What is this?" in messages[1]["content"]
        assert "image data removed" in messages[1]["content"]
        # Non-image messages unchanged
        assert messages[0]["content"] == "describe"
        assert messages[2]["content"] == "It's a cat."

    def test_compact_messages_strips_images(self):
        """compact_messages should strip base64 from image messages."""
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "[image] test"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "A" * 1000},
                    },
                ],
            },
            {"role": "assistant", "content": "Result"},
            {"role": "user", "content": "Thanks"},
            {"role": "assistant", "content": "You're welcome"},
        ]
        result = compact_messages(messages)
        for msg in result:
            content = msg.get("content", "")
            if isinstance(content, list):
                # Should not happen — all lists should be flattened
                assert False, "List content survived compaction"
            assert "base64," not in str(content) or "A" * 100 not in str(content)


# ---------------------------------------------------------------------------
# Token estimation with images
# ---------------------------------------------------------------------------


class TestEstimateTokensImage:
    def test_text_only(self):
        messages = [{"role": "user", "content": "hello world"}]
        tokens = estimate_tokens(messages)
        assert tokens > 0

    def test_image_content_adds_estimate(self):
        text_messages = [{"role": "user", "content": "hello"}]
        image_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,abc"},
                    },
                ],
            }
        ]
        text_tokens = estimate_tokens(text_messages)
        image_tokens = estimate_tokens(image_messages)
        # Image version should add _IMAGE_TOKEN_ESTIMATE
        assert (
            image_tokens >= text_tokens + _IMAGE_TOKEN_ESTIMATE - 10
        )  # allow small variance

    def test_multiple_images(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "compare"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,a"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,b"},
                    },
                ],
            }
        ]
        tokens = estimate_tokens(messages)
        assert tokens >= 2 * _IMAGE_TOKEN_ESTIMATE


# ---------------------------------------------------------------------------
# Cache skip for vision
# ---------------------------------------------------------------------------


class TestHasImageContent:
    def test_no_images(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        assert _has_image_content(messages) is False

    def test_with_images(self):
        messages = [
            {"role": "user", "content": "hello"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            },
        ]
        assert _has_image_content(messages) is True

    def test_list_without_images(self):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "just text"},
                ],
            },
        ]
        assert _has_image_content(messages) is False


# ---------------------------------------------------------------------------
# _model_supports_vision
# ---------------------------------------------------------------------------


class TestModelSupportsVision:
    def test_returns_true_for_known_model(self):
        with (
            patch("litellm.get_model_info", return_value={"supports_vision": True}),
            patch("litellm.supports_vision", return_value=True),
        ):
            assert _model_supports_vision("gpt-5.5") is True

    def test_returns_false_for_known_no_vision(self):
        with (
            patch("litellm.get_model_info", return_value={"supports_vision": False}),
            patch("litellm.supports_vision", return_value=False),
        ):
            assert _model_supports_vision("gpt-3.5-turbo") is False

    def test_returns_none_for_unknown_model(self):
        """Models not in litellm's registry should return None (try optimistically)."""
        with patch("litellm.get_model_info", side_effect=Exception("not mapped")):
            assert _model_supports_vision("openai/local-model") is None

    def test_returns_none_on_supports_vision_exception(self):
        with (
            patch("litellm.get_model_info", return_value={}),
            patch("litellm.supports_vision", side_effect=Exception("error")),
        ):
            assert _model_supports_vision("some-model") is None


# ---------------------------------------------------------------------------
# _is_vision_rejection
# ---------------------------------------------------------------------------


class TestIsVisionRejection:
    def test_matches_image_input(self):
        assert _is_vision_rejection(
            AgentError("This model does not support image input")
        )

    def test_matches_image_content(self):
        assert _is_vision_rejection(AgentError("invalid image content in request"))

    def test_matches_vision_keyword(self):
        assert _is_vision_rejection(AgentError("vision is not supported"))

    def test_matches_multimodal(self):
        assert _is_vision_rejection(AgentError("multimodal content not allowed"))

    def test_matches_image_url(self):
        assert _is_vision_rejection(AgentError("image_url is not supported"))

    def test_matches_glm_content_type_invalid(self):
        """GLM rejects the typed content array with this exact message."""
        assert _is_vision_rejection(
            AgentError(
                "litellm.BadRequestError: OpenAIException - "
                "messages.content.type is invalid, allowed values: ['text']"
            )
        )

    def test_no_match_does_not_support_generic(self):
        """'does not support' alone (without image/vision keywords) should NOT match."""
        assert not _is_vision_rejection(AgentError("model does not support seed"))

    def test_no_match_invalid_content_generic(self):
        """'invalid content' alone should NOT match."""
        assert not _is_vision_rejection(AgentError("invalid content length"))

    def test_no_match_auth(self):
        assert not _is_vision_rejection(AgentError("authentication failed"))

    def test_no_match_rate_limit(self):
        assert not _is_vision_rejection(AgentError("rate limit exceeded"))

    def test_no_match_timeout(self):
        assert not _is_vision_rejection(AgentError("connection timeout"))

    def test_no_match_generic(self):
        assert not _is_vision_rejection(AgentError("server error 500"))

    def test_matches_vllm_image_limit(self):
        """vLLM's wording for a text-only model (issue #35)."""
        assert _is_vision_rejection(
            AgentError(
                "LLM call failed: litellm.BadRequestError: OpenAIException - "
                "At most 0 image(s) may be provided in one prompt. (parameter=image)"
            )
        )


class TestIsVisionCapabilityRejection:
    def test_vllm_zero_images(self):
        assert _is_vision_capability_rejection(
            AgentError("At most 0 image(s) may be provided in one prompt.")
        )

    def test_does_not_support(self):
        assert _is_vision_capability_rejection(
            AgentError("This model does not support image input")
        )

    def test_glm_content_type(self):
        assert _is_vision_capability_rejection(
            AgentError("messages.content.type is invalid, allowed values: ['text']")
        )

    def test_too_large_is_about_this_image(self):
        assert not _is_vision_capability_rejection(
            AgentError("image exceeds 5 MB maximum")
        )

    def test_unsupported_format_is_about_this_image(self):
        assert not _is_vision_capability_rejection(
            AgentError("You uploaded an unsupported image.")
        )

    def test_format_not_supported_is_about_this_image(self):
        assert not _is_vision_capability_rejection(
            AgentError("image format is not supported")
        )


# ---------------------------------------------------------------------------
# _resolve_model_str
# ---------------------------------------------------------------------------


class TestResolveModelStr:
    def test_lmstudio(self):
        assert _resolve_model_str("lmstudio", "qwen2-vl") == "openai/qwen2-vl"

    def test_huggingface(self):
        assert (
            _resolve_model_str("huggingface", "huggingface/my-model")
            == "huggingface/my-model"
        )

    def test_huggingface_no_prefix(self):
        assert _resolve_model_str("huggingface", "my-model") == "huggingface/my-model"

    def test_openrouter(self):
        assert (
            _resolve_model_str("openrouter", "meta-llama/llama-3")
            == "openrouter/meta-llama/llama-3"
        )

    def test_openrouter_double_prefix(self):
        assert (
            _resolve_model_str("openrouter", "openrouter/openrouter/free")
            == "openrouter/openrouter/free"
        )

    def test_generic(self):
        assert _resolve_model_str("generic", "my-model") == "openai/my-model"

    def test_chatgpt(self):
        assert _resolve_model_str("chatgpt", "gpt-5.5") == "chatgpt/gpt-5.5"

    def test_chatgpt_double_prefix(self):
        assert (
            _resolve_model_str("chatgpt", "chatgpt/chatgpt/gpt-5.5")
            == "chatgpt/gpt-5.5"
        )

    def test_unknown_provider(self):
        assert _resolve_model_str("other", "model-x") == "model-x"


# ---------------------------------------------------------------------------
# read_file hint for images
# ---------------------------------------------------------------------------


class TestReadFileImageHint:
    def test_read_file_suggests_view_image(self, tmp_path, png_file):
        from swival.tools import _read_file

        result = _read_file(str(png_file), str(tmp_path))
        assert result.startswith("error:")
        assert "view_image" in result

    def test_read_file_binary_no_image_ext(self, tmp_path):
        from swival.tools import _read_file

        f = tmp_path / "data.bin"
        f.write_bytes(b"\x00\x01\x02\x03")
        result = _read_file(str(f), str(tmp_path))
        assert result.startswith("error:")
        assert "binary file" in result
        assert "view_image" not in result


# ---------------------------------------------------------------------------
# continue_here synthetic detection
# ---------------------------------------------------------------------------


class TestContinueHereSyntheticDetection:
    def test_image_prefix_is_synthetic(self):
        from swival.continue_here import _is_synthetic

        assert _is_synthetic("[image] Describe and analyze the attached image(s).")

    def test_image_prefix_with_question(self):
        from swival.continue_here import _is_synthetic

        assert _is_synthetic("[image] What is in this photo?")


# ---------------------------------------------------------------------------
# Image rejection recovery across turns (issue #35)
# ---------------------------------------------------------------------------


def _image_message():
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "[image] Describe the attached image(s)."},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + "A" * 64},
            },
        ],
    }


class TestImagePending:
    def test_no_messages(self):
        assert _image_pending([]) is False

    def test_no_image(self):
        assert _image_pending([{"role": "user", "content": "hi"}]) is False

    def test_image_is_last(self):
        assert _image_pending([{"role": "user", "content": "hi"}, _image_message()])

    def test_user_text_after_image_still_pending(self):
        """The REPL appends the next prompt after the unanswered image."""
        msgs = [_image_message(), {"role": "user", "content": "no images please"}]
        assert _image_pending(msgs)

    def test_assistant_reply_after_image_not_pending(self):
        msgs = [_image_message(), {"role": "assistant", "content": "It shows a cat."}]
        assert _image_pending(msgs) is False


_VLLM_REJECTION = (
    "LLM call failed: litellm.BadRequestError: OpenAIException - "
    "At most 0 image(s) may be provided in one prompt. (parameter=image)"
)


def _names(tools):
    return [t["function"]["name"] for t in tools]


class TestImageRejectionRecovery:
    @pytest.fixture(autouse=True)
    def _fresh_rejection_registry(self, monkeypatch):
        monkeypatch.setattr(agent, "_VISION_REJECTED_MODELS", set())
        monkeypatch.setattr(agent, "_model_supports_vision", lambda _m: None)

    @staticmethod
    def _tools():
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "parameters": {"type": "object", "properties": {}},
                },
            }
            for name in ("read_file", "view_image")
        ]

    @staticmethod
    def _final(text="done"):
        return make_message(text), "stop", [], 0, (0, 0)

    def _run(
        self, tmp_path, messages, fake, target="swival.agent.call_llm", **overrides
    ):
        kwargs = build_loop_kwargs(tmp_path, max_turns=3) | {
            "api_base": "http://127.0.0.1:1234",
            "model_id": "text-only-model",
            "context_length": None,
            **overrides,
        }
        with patch(target, side_effect=fake):
            return agent.run_agent_loop(messages, self._tools(), **kwargs)

    def _record(self, reject_first=None):
        """Record each request as (messages, tools). With *reject_first*, the
        first call raises what it returns and later calls succeed."""
        calls = []

        def fake_call_llm(*args, **kwargs):
            msgs = args[2]
            tools_arg = args[7] if len(args) > 7 else kwargs.get("tools")
            calls.append((copy.deepcopy(msgs), tools_arg))
            if len(calls) == 1 and reject_first is not None:
                raise reject_first()
            return self._final()

        return calls, fake_call_llm

    def test_stale_image_from_previous_turn_is_dropped_and_retried(self, tmp_path):
        """An image left in history by an earlier turn is dropped, the call
        retried, and view_image withdrawn."""
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "look at the png"},
            _image_message(),
            {"role": "user", "content": "the model does not support images"},
        ]
        calls, fake = self._record(lambda: AgentError(_VLLM_REJECTION))

        result = self._run(tmp_path, messages, fake)

        assert result[0] == "done"
        assert len(calls) == 2
        assert _has_image_content(calls[0][0])
        assert not _has_image_content(calls[1][0])
        fallback = [
            m
            for m in calls[1][0]
            if isinstance(m.get("content"), str)
            and m["content"].startswith(_IMAGE_SYNTHETIC_PREFIX)
        ]
        assert len(fallback) == 1
        assert "could not be analyzed" in fallback[0]["content"]
        assert "At most 0 image(s)" in fallback[0]["content"]
        assert not _has_image_content(messages)
        assert _names(calls[0][1]) == ["read_file", "view_image"]
        assert _names(calls[1][1]) == ["read_file"]

    def test_uncategorized_400_with_pending_image_is_treated_as_rejection(
        self, tmp_path
    ):
        """Provider wording varies; a request-shaped 4xx while an image is in
        flight gets one retry without the image."""

        def bad_request():
            err = AgentError("LLM call failed: BadRequestError: unprocessable")
            err._request_shaped = True
            return err

        messages = [{"role": "system", "content": "sys"}, _image_message()]
        calls, fake = self._record(bad_request)

        result = self._run(tmp_path, messages, fake)

        assert result[0] == "done"
        assert len(calls) == 2
        assert not _has_image_content(calls[1][0])
        assert "view_image" in _names(calls[1][1])

    def test_content_specific_rejection_keeps_view_image(self, tmp_path):
        """A vision-capable provider complaining about this image must not
        withdraw the tool: the model may try a smaller one."""
        messages = [{"role": "system", "content": "sys"}, _image_message()]
        calls, fake = self._record(
            lambda: AgentError("LLM call failed: image exceeds 5 MB maximum")
        )

        result = self._run(tmp_path, messages, fake)

        assert result[0] == "done"
        assert len(calls) == 2
        assert not _has_image_content(calls[1][0])
        assert "view_image" in _names(calls[1][1])
        assert agent._VISION_REJECTED_MODELS == set()

    def _run_provider(self, tmp_path, messages, rejection):
        """Run the loop through the real call_llm, against a provider that
        rejects any request with an image in it.
        Returns whether each request sent had an image, and the outcome."""
        sent = []

        def fake_completion(**kwargs):
            sent.append(_has_image_content(kwargs["messages"]))
            if sent[-1]:
                raise rejection
            choice = SimpleNamespace(message=make_message("done"), finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=None)

        with patch("time.sleep"):
            try:
                outcome = self._run(
                    tmp_path,
                    messages,
                    fake_completion,
                    target="litellm.completion",
                    model_id="gpt-6-sol",
                    llm_kwargs={"provider": "generic", "max_retries": 2},
                )
            except AgentError as e:
                outcome = e
        return sent, outcome

    @pytest.mark.parametrize(
        "rejection, sent_expected",
        [
            (policy_violation(), [True, True]),
            (policy_violation("Rejected by our safety system."), [True]),
        ],
        ids=["prompt-rejection", "other-policy-error"],
    )
    def test_policy_rejection_keeps_the_image(self, tmp_path, rejection, sent_expected):
        """A policy rejection that does not blame the image is reported with
        the image still in place."""
        messages = [{"role": "system", "content": "sys"}, _image_message()]
        before = copy.deepcopy(messages)

        sent, outcome = self._run_provider(tmp_path, messages, rejection)

        assert isinstance(outcome, AgentError)
        assert sent == sent_expected
        assert messages == before

    @pytest.mark.parametrize(
        "rejection, sent_expected",
        [
            (
                policy_violation(
                    "Your image was flagged as violating our usage policy."
                ),
                [True, False],
            ),
            (
                policy_violation(PROMPT_REJECTION + " The attached image was flagged."),
                [True, False],
            ),
            (
                litellm.InternalServerError(
                    message="media encoding failed", llm_provider="openai", model="x"
                ),
                [True, False],
            ),
            (
                litellm.RateLimitError(
                    message="Rate limit reached on images per minute",
                    llm_provider="openai",
                    model="x",
                ),
                [True, True, False],
            ),
        ],
        ids=[
            "image-policy-error",
            "prompt-rejection-naming-the-image",
            "server-cannot-encode-the-image",
            "rate-limit-naming-the-image",
        ],
    )
    def test_rejection_naming_the_image_strips_it(
        self, tmp_path, rejection, sent_expected
    ):
        """The image is dropped instead of being sent again.

        A rate limit still gets its normal retries first.
        """
        messages = [{"role": "system", "content": "sys"}, _image_message()]

        sent, outcome = self._run_provider(tmp_path, messages, rejection)

        assert outcome[0] == "done"
        assert sent == sent_expected
        assert not _has_image_content(messages)

    def test_unrelated_error_with_pending_image_is_not_retried(self, tmp_path):
        messages = [{"role": "system", "content": "sys"}, _image_message()]
        calls, fake = self._record(
            lambda: AgentError("LLM call failed: connection timeout")
        )

        with pytest.raises(AgentError, match="connection timeout"):
            self._run(tmp_path, messages, fake)

        assert len(calls) == 1
        assert _has_image_content(messages)

    def test_rejection_is_remembered_for_later_loops(self, tmp_path):
        """Once a model has refused an image, a fresh loop for the same model
        does not offer view_image at all."""
        messages = [{"role": "system", "content": "sys"}, _image_message()]
        _, fake = self._record(lambda: AgentError(_VLLM_REJECTION))
        self._run(tmp_path, messages, fake)

        calls, fake = self._record()
        self._run(
            tmp_path,
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            fake,
        )
        assert _names(calls[0][1]) == ["read_file"]

    def test_analyzed_image_is_stripped_after_model_switch(self, tmp_path):
        """After a model switch, an already answered image is stripped without
        the note meant for an unanswered one."""
        messages = [
            {"role": "system", "content": "sys"},
            _image_message(),
            {"role": "assistant", "content": "It shows a cat."},
            {"role": "user", "content": "and now?"},
        ]
        calls, fake = self._record(lambda: AgentError(_VLLM_REJECTION))

        result = self._run(tmp_path, messages, fake)

        assert result[0] == "done"
        assert len(calls) == 2
        assert not _has_image_content(calls[1][0])
        assert "the model rejected it" in messages[1]["content"]
        assert not any(
            isinstance(m.get("content"), str)
            and "could not be analyzed" in m["content"]
            for m in messages
        )

    def test_rejection_memory_is_per_endpoint(self, tmp_path):
        """The same model id on another endpoint may well be a different
        server with a vision projector loaded."""
        messages = [{"role": "system", "content": "sys"}, _image_message()]
        _, fake = self._record(lambda: AgentError(_VLLM_REJECTION))
        self._run(tmp_path, messages, fake)

        calls, fake = self._record()
        self._run(
            tmp_path,
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            fake,
            api_base="http://127.0.0.1:9999",
        )
        assert "view_image" in _names(calls[0][1])
