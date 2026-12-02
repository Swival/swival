"""Tests for the REPL front end: output routing, queueing, interrupts,
suspension and the status region."""

import collections
import contextlib
import io
import queue
import signal
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from prompt_toolkit.document import Document
from rich.console import Console
from rich.text import Text

from conftest import styled_console
from swival import fmt
from swival.repl_ui import (
    ReplEvent,
    ReplUI,
    _BorderControl,
    _CommandSlot,
    _interrupt_main_thread,
    _is_exit_command,
    _OutputRouter,
    _render_ansi,
    _ShrinkWrap,
    _SpinnerSlot,
    _StreamSlot,
    _with_right_hint,
)


def test_live_renderer_does_not_emit_external_terminal_controls():
    out = _render_ansi(Text("before\x0e\x1b(0after"), 80)
    assert "\x0e" not in out and "\x1b(0" not in out
    assert "before" in out and "after" in out


class _ImmediateLoop:
    """Stand-in event loop that runs callbacks on the calling thread."""

    def __init__(self):
        self.calls = 0

    def call_soon_threadsafe(self, fn, *args, context=None):
        self.calls += 1
        fn(*args)


class _FakeApp:
    def __init__(self):
        self.loop = _ImmediateLoop()
        self.results = queue.Queue()

    is_done = False

    def exit(self, *, result=None, exception=None, style=""):
        self.results.put(result)

    def invalidate(self):
        pass


class _FakeSession:
    """Scripted prompt session.

    Each script entry is a string to return, an exception instance to raise,
    or ``"<block>"`` to behave like a real prompt: call ``pre_run`` and wait
    until ``app.exit()`` supplies a result.
    """

    def __init__(self, script):
        self.script = list(script)
        self.app = _FakeApp()
        self.default_buffer = SimpleNamespace(text="", document=Document(""))
        self.calls = []

    def prompt(self, message=None, *, default="", pre_run=None):
        self.calls.append(default)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            if item != "<block>":
                return item
        if pre_run is not None:
            pre_run()
        return self.app.results.get(timeout=5)


def _make_ui(session, *, conversation=False):
    return ReplUI(session, has_conversation=lambda: conversation)


@pytest.fixture
def animated(monkeypatch):
    monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
    monkeypatch.setattr(fmt, "_console", styled_console(io.StringIO()))


def _plain(renderable, width: int = 80) -> str:
    return Text.from_ansi(_render_ansi(renderable, width)).plain


def _lines_text(lines) -> str:
    return "\n".join("".join(text for _style, text in line) for line in lines)


def _in_real_app(monkeypatch, tmp_path, cols: int, rows: int, body):
    """Call body(ui, draw) inside a real prompt session of cols x rows.

    draw() lays out the whole screen and returns its rows as plain text.
    """
    import asyncio

    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.data_structures import Size
    from prompt_toolkit.layout.mouse_handlers import MouseHandlers
    from prompt_toolkit.layout.screen import Screen, WritePosition

    async def run():
        ui = ReplUI(
            has_conversation=lambda: False,
            toolbar_fragments=lambda: [("class:bottom-toolbar", " ctx 4%")],
        )
        ui.build_session(
            history_path=str(tmp_path / ".swival" / "hist"), completer=None
        )
        app = ui._session.app
        app.loop = asyncio.get_running_loop()
        app.renderer._last_size = Size(rows=rows, columns=cols)
        app.renderer._min_available_height = rows
        monkeypatch.setattr(ui, "_terminal_size", lambda: (cols, rows))

        def draw() -> list[str]:
            screen = Screen()
            app.layout.container.write_to_screen(
                screen, MouseHandlers(), WritePosition(0, 0, cols, rows), "", True, None
            )
            return [
                "".join(screen.data_buffer[y][x].char for x in range(cols))
                for y in range(rows)
            ]

        try:
            with set_app(app):
                return body(ui, draw)
        finally:
            await app.cancel_and_wait_for_background_tasks()

    return asyncio.run(run())


# ---------------------------------------------------------------------------
# Output router
# ---------------------------------------------------------------------------


class TestOutputRouter:
    def test_direct_write_when_no_prompt(self):
        router = _OutputRouter()
        err = io.StringIO()
        router.set_target("stderr", err)
        router.write("stderr", "hello\n")
        router.write("stderr", "partial")
        assert err.getvalue() == "hello\npartial"

    def test_partial_lines_wait_while_prompt_active(self):
        router = _OutputRouter()
        err = io.StringIO()
        router.set_target("stderr", err)
        loop = _ImmediateLoop()
        router.prompt_started(object(), loop, None)
        router.write("stderr", "abc")
        assert err.getvalue() == ""
        router.write("stderr", "d\nef")
        assert err.getvalue() == "abcd\n"
        router.prompt_finished()
        assert err.getvalue() == "abcd\nef"

    def test_order_preserved_across_channels(self):
        router = _OutputRouter()
        out, err = io.StringIO(), io.StringIO()
        router.set_target("stdout", out)
        router.set_target("stderr", err)
        router.prompt_started(object(), _ImmediateLoop(), None)
        router.write("stderr", "one\n")
        router.write("stdout", "two\n")
        router.write("stderr", "three\n")
        assert err.getvalue() == "one\nthree\n"
        assert out.getvalue() == "two\n"

    def test_flush_partial_pushes_incomplete_line(self):
        router = _OutputRouter()
        err = io.StringIO()
        router.set_target("stderr", err)
        router.prompt_started(object(), _ImmediateLoop(), None)
        router.write("stderr", "no newline")
        router.flush_partial()
        assert err.getvalue() == "no newline"

    def test_closed_loop_does_not_lose_output(self):
        class _ClosedLoop:
            def call_soon_threadsafe(self, fn, *args, context=None):
                raise RuntimeError("loop closed")

        router = _OutputRouter()
        err = io.StringIO()
        router.set_target("stderr", err)
        router.prompt_started(object(), _ClosedLoop(), None)
        router.write("stderr", "late\n")
        router.prompt_finished()
        assert err.getvalue() == "late\n"


# ---------------------------------------------------------------------------
# Queueing and recall
# ---------------------------------------------------------------------------


class TestQueueing:
    def test_idle_submission_is_not_marked_queued(self):
        ui = _make_ui(_FakeSession([]))
        ui._submit("hello")
        assert ui.queued == []
        event = ui.next_event(timeout=0)
        assert event == ReplEvent("line", "hello")

    def test_busy_submission_is_queued_until_consumed(self):
        ui = _make_ui(_FakeSession([]))
        ui.set_busy(True)
        ui._submit("later")
        assert ui.queued == ["later"]
        assert ui.live_visible()
        ui.set_busy(False)
        assert ui.next_event(timeout=0).text == "later"
        assert ui.queued == []

    def test_blank_submission_ignored(self):
        ui = _make_ui(_FakeSession([]))
        ui._submit("   \n ")
        assert ui.next_event(timeout=0) is None

    def test_recall_moves_busy_lines_to_editor_and_keeps_exit(self):
        ui = _make_ui(_FakeSession([]))
        ui._submit("typed while idle")
        ui.set_busy(True)
        ui._submit("follow-up one")
        ui._submit("follow-up two")
        ui._submit("/exit")
        ui.recall_queued()
        texts = []
        while True:
            event = ui.next_event(timeout=0)
            if event is None:
                break
            texts.append(event.text)
        assert texts == ["typed while idle", "/exit"]
        assert ui._recalled == "follow-up one\n\nfollow-up two"
        assert ui.queued == []

    def test_recall_with_nothing_queued_is_noop(self):
        ui = _make_ui(_FakeSession([]))
        ui.recall_queued()
        assert ui._recalled is None
        assert ui.flash_text() is None

    def test_next_event_timeout(self):
        ui = _make_ui(_FakeSession([]))
        started = time.monotonic()
        assert ui.next_event(timeout=0.05) is None
        assert time.monotonic() - started < 1

    def test_steering_needs_a_running_turn_and_plain_text(self):
        ui = _make_ui(_FakeSession([]))
        assert not ui.steer("leave the tests alone")
        with ui.turn():
            assert not ui.steer("/compact")
            assert not ui.steer("   ")
            assert ui.steer("leave the tests alone")
        assert ui.steering_pending()

    def test_ctrl_c_while_a_turn_starts_leaves_it_idle(self, monkeypatch):
        ui = _make_ui(_FakeSession([]))

        def interrupted(busy):
            raise KeyboardInterrupt

        monkeypatch.setattr(ui, "set_busy", interrupted)
        with pytest.raises(KeyboardInterrupt):
            with ui.turn():
                pass
        assert not ui.steer("leave the tests alone")

    def test_corrections_run_first_in_typed_order_as_one_handoff(self):
        ui = _make_ui(_FakeSession([]))
        with ui.turn():
            ui._submit("queued follow-up")
            ui.steer("edit the tests")
            ui.steer("actually, leave them alone")
            assert ui.live_visible()
        event = ui.next_event(timeout=0)
        assert event == ReplEvent(
            "line",
            "edit the tests\n\nactually, leave them alone",
            queued=True,
            handoff=True,
        )
        assert not ui.steering_pending()
        assert ui.next_event(timeout=0).text == "queued follow-up"

    def test_steering_wakes_a_waiting_next_event(self):
        ui = _make_ui(_FakeSession([]))
        with ui.turn():
            threading.Timer(0.05, ui.steer, args=("stop that",)).start()
            started = time.monotonic()
            event = ui.next_event(timeout=5)
        assert event.handoff and time.monotonic() - started < 2

    def test_recalls_keep_corrections_first_and_add_up(self):
        ui = _make_ui(_FakeSession([]))
        with ui.turn():
            ui._submit("queued follow-up")
            ui.steer("leave the tests alone")
            ui.recall_queued()
        assert not ui.steering_pending()
        assert ui._recalled == "leave the tests alone\n\nqueued follow-up"
        # A second recall before the next prompt adds to the first.
        ui.prepend_to_editor("edit the docs")
        assert ui._recalled == (
            "edit the docs\n\nleave the tests alone\n\nqueued follow-up"
        )

    def test_recall_skips_a_prompt_that_already_accepted_its_line(self):
        session = _FakeSession(["/exit"])
        ui = _make_ui(session)
        session.app.is_done = True
        session.default_buffer.text = "accepted line"
        ui._router.prompt_started(session.app, session.app.loop, None)
        ui.prepend_to_editor("leave the tests alone")
        assert session.default_buffer.text == "accepted line"
        ui._router.prompt_finished()
        ui.start()
        try:
            assert ui.next_event(timeout=5).text == "/exit"
        finally:
            ui.stop()
        # The next prompt opens with it instead.
        assert session.calls[0] == "leave the tests alone"

    def test_exit_command_detection(self):
        assert _is_exit_command("/exit")
        assert _is_exit_command("  /QUIT  ")
        assert _is_exit_command("/exit\nmore")
        assert _is_exit_command("/exit now")
        assert not _is_exit_command("hello")
        assert not _is_exit_command("/copy")


# ---------------------------------------------------------------------------
# Ctrl-C at an idle prompt
# ---------------------------------------------------------------------------


class TestIdleInterrupt:
    def test_clears_pending_text_without_arming(self):
        session = _FakeSession([])
        session.default_buffer.text = "half typed"
        ui = _make_ui(session, conversation=True)
        assert ui._handle_idle_interrupt() is False
        assert ui._ctrl_c_armed is False

    def test_arms_then_exits_with_conversation(self, capsys):
        ui = _make_ui(_FakeSession([]), conversation=True)
        assert ui._handle_idle_interrupt() is False
        assert "Press Ctrl-C again" in capsys.readouterr().err
        assert ui._handle_idle_interrupt() is True

    def test_exits_immediately_without_conversation(self):
        ui = _make_ui(_FakeSession([]), conversation=False)
        assert ui._handle_idle_interrupt() is True

    def test_interrupt_turn_is_debounced(self, monkeypatch):
        sent = []
        monkeypatch.setattr(
            "swival.repl_ui._interrupt_main_thread", lambda: sent.append(1)
        )
        ui = _make_ui(_FakeSession([]))
        ui.set_busy(True)
        ui.interrupt_turn()
        ui.interrupt_turn()
        assert sent == [1]
        assert ui.flash_text() == "interrupting…"


# ---------------------------------------------------------------------------
# UI thread
# ---------------------------------------------------------------------------


class TestUiThread:
    def _collect(self, ui, count, timeout=5):
        events = []
        deadline = time.monotonic() + timeout
        while len(events) < count and time.monotonic() < deadline:
            event = ui.next_event(timeout=0.1)
            if event is not None:
                events.append(event)
        return events

    def test_scripted_lines_become_events_then_exit(self):
        session = _FakeSession(["hello", "world", EOFError()])
        ui = _make_ui(session)
        original_err = sys.stderr
        ui.start()
        try:
            assert sys.stderr is not original_err
            events = self._collect(ui, 3)
        finally:
            ui.stop()
        assert sys.stderr is original_err
        assert [e.kind for e in events] == ["line", "line", "exit"]
        assert [e.text for e in events[:2]] == ["hello", "world"]

    def test_exit_command_stops_prompting(self):
        session = _FakeSession(["/exit", "never read"])
        ui = _make_ui(session)
        ui.start()
        try:
            events = self._collect(ui, 2)
        finally:
            ui.stop()
        assert events[0].text == "/exit"
        assert events[1].kind == "exit"
        assert session.script == ["never read"]

    def test_double_ctrl_c_exits(self):
        session = _FakeSession([KeyboardInterrupt(), KeyboardInterrupt()])
        ui = _make_ui(session, conversation=True)
        ui.start()
        try:
            events = self._collect(ui, 1)
        finally:
            ui.stop()
        assert events[0].kind == "exit"
        assert len(session.calls) == 2

    def test_eof_while_busy_is_ignored(self):
        session = _FakeSession([EOFError(), "after"])
        ui = _make_ui(session)
        ui.set_busy(True)
        ui.start()
        try:
            events = self._collect(ui, 1)
        finally:
            ui.stop()
        assert events[0].text == "after"

    def test_exhausted_script_is_treated_as_eof(self):
        session = _FakeSession([StopIteration()])
        ui = _make_ui(session)
        ui.start()
        try:
            events = self._collect(ui, 1)
        finally:
            ui.stop()
        assert events[0].kind == "exit"

    def test_stop_unblocks_a_waiting_prompt(self):
        session = _FakeSession(["<block>"])
        ui = _make_ui(session)
        ui.start()
        time.sleep(0.2)
        ui.stop()
        assert not ui._thread.is_alive()

    def test_suspension_parks_prompt_and_restores_draft(self):
        session = _FakeSession(["<block>", "<block>"])
        ui = _make_ui(session)
        ui.start()
        try:
            time.sleep(0.2)
            assert ui._router.app is not None
            session.default_buffer.text = "draft"
            session.default_buffer.document = Document("draft", 3)
            real_err = ui._original_streams["stderr"]
            with ui.suspended():
                assert ui._parked.is_set()
                assert sys.stderr is real_err
                assert ui._router.app is None
            deadline = time.monotonic() + 5
            while len(session.calls) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(session.calls) == 2
            restored = session.calls[1]
            assert isinstance(restored, Document)
            assert restored.text == "draft"
            assert restored.cursor_position == 3
        finally:
            ui.stop()

    def test_nested_suspension_resumes_once(self):
        session = _FakeSession(["<block>", "<block>"])
        ui = _make_ui(session)
        ui.start()
        try:
            time.sleep(0.2)
            with ui.suspended():
                with ui.suspended():
                    assert ui._suspend_count == 2
                assert ui._parked.is_set()
                assert ui._suspend_count == 1
            deadline = time.monotonic() + 5
            while len(session.calls) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(session.calls) == 2
        finally:
            ui.stop()

    def test_stuck_ui_thread_is_reported_not_waited_for(self, monkeypatch):
        class _StuckSession(_FakeSession):
            def prompt(self, message=None, *, default="", pre_run=None):
                self.calls.append(default)
                pre_run()
                time.sleep(1.0)
                return "late"

        monkeypatch.setattr("swival.repl_ui._PARK_TIMEOUT", 0.2)
        session = _StuckSession([])
        ui = _make_ui(session)
        real_err = io.StringIO()
        ui.start()
        try:
            time.sleep(0.1)
            ui._original_streams["stderr"] = real_err
            started = time.monotonic()
            with ui.suspended():
                pass
            assert time.monotonic() - started < 0.9
            assert "did not release the terminal" in real_err.getvalue()
        finally:
            ui.stop()
            time.sleep(1.2)

    def test_output_during_prompt_goes_above_it(self):
        session = _FakeSession(["<block>"])
        ui = _make_ui(session)
        captured = io.StringIO()
        ui.start()
        try:
            time.sleep(0.2)
            ui._router.set_target("stderr", captured)
            print("above the prompt", file=sys.stderr)
            assert captured.getvalue() == "above the prompt\n"
            assert session.app.loop.calls >= 1
        finally:
            ui.stop()


# ---------------------------------------------------------------------------
# Status region rendering
# ---------------------------------------------------------------------------


class TestRendering:
    def test_spinner_slot_renders_phase_and_suffix(self):
        slot = _SpinnerSlot("Thinking (turn 2/5)")
        text = _render_ansi(slot.render(80, 5), 80)
        assert "Thinking (turn 2/5)" in text

    def test_spinner_slots_advance_frames_over_time(self):
        # Each redraw builds a fresh Rich Spinner, whose animation clock
        # starts at its first render, so the glyph must follow the slot's
        # own elapsed time or the spinner freezes on frame zero.
        for slot in (_SpinnerSlot("Thinking"), _CommandSlot("ls", None)):
            frames = set()
            for elapsed in (0.0, 0.1, 0.2, 0.3):
                slot.started = time.monotonic() - elapsed
                frames.add(
                    Text.from_ansi(_render_ansi(slot.render(80, 5), 80)).plain[:4]
                )
            assert len(frames) > 1, type(slot).__name__

    def test_command_slot_shows_bar_with_timeout(self):
        slot = _CommandSlot("sleep 5", 30)
        text = _render_ansi(slot.render(100, 5), 100)
        assert "Running sleep 5" in text
        assert "of timeout" in text

    def test_command_slot_without_timeout(self):
        slot = _CommandSlot("x" * 80, None)
        text = _render_ansi(slot.render(100, 5), 100)
        assert "of timeout" not in text
        assert "…" in text

    def test_stream_slot_tails_answer(self):
        slot = _StreamSlot()
        assert slot.render(80, 3) is None
        slot.update(answer="\n".join(f"line {i}" for i in range(10)))
        text = _render_ansi(slot.render(80, 3), 80)
        assert "line 9" in text
        assert "line 0" not in text

    def test_stream_slot_draws_one_snapshot_while_the_agent_updates_it(self):
        slot = _StreamSlot()
        slot.update(answer="first")
        wrap = slot._rows

        def cleared_midway(*args):
            slot.update()
            return wrap(*args)

        slot._rows = cleared_midway
        assert "first" in _lines_text(slot.render_lines(80, 3))

    def test_live_lines_include_queued_lines(self):
        ui = _make_ui(_FakeSession([]))
        ui.set_busy(True)
        ui._submit("first queued")
        ui._submit("second queued")
        text = _lines_text(ui.live_lines(80, 24, 4))
        assert "queued" in text
        assert "first queued" in text
        assert "second queued" in text

    def test_live_lines_tolerate_slot_failure(self):
        class _Broken(_SpinnerSlot):
            def render(self, width, budget):
                raise RuntimeError("boom")

        ui = _make_ui(_FakeSession([]))
        with ui._slot(_Broken("x")):
            assert ui.live_lines(80, 24, 4) == []

    def test_toolbar_flash_overrides_fragments(self):
        ui = ReplUI(
            _FakeSession([]),
            has_conversation=lambda: False,
            toolbar_fragments=lambda: [("class:bottom-toolbar", "ctx 3%")],
        )
        assert ("class:bottom-toolbar", "ctx 3%") in ui.toolbar()
        ui.flash("queued")
        assert any("queued" in t for _s, t in ui.toolbar())

    def test_right_hint_needs_room(self):
        base = [("", "ctx 3%")]
        assert _with_right_hint(base, "hint", None) == base
        assert _with_right_hint(base, "hint", 12) == base
        wide = _with_right_hint(base, "hint", 40)
        assert "".join(t for _s, t in wide).endswith("hint")
        assert len("".join(t for _s, t in wide)) == 38

    def test_placeholder_and_prompt_follow_busy_state(self, monkeypatch):
        monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
        ui = _make_ui(_FakeSession([]))
        assert "Ask anything" in ui.placeholder()
        assert ui.prompt_style() == "class:prompt"
        assert ui.border_phase() is None
        assert ui._border_style() == "class:frame.border"
        ui.set_busy(True)
        assert "queues" in ui.placeholder()
        assert ui.prompt_style() == "class:prompt.busy"
        assert 0 <= ui.border_phase() < 1
        assert ui._border_style().startswith("class:frame.border class:frame.border.s")

    def test_border_stays_still_without_animations(self, monkeypatch):
        monkeypatch.setattr(fmt, "animations_enabled", lambda: False)
        ui = _make_ui(_FakeSession([]))
        ui.set_busy(True)
        assert ui.border_phase() is None
        assert ui._border_style() == "class:frame.border"
        assert ui._animating() is False

    def test_shrink_wrap_caps_height_at_preferred(self):
        from prompt_toolkit.layout import Window
        from prompt_toolkit.layout.controls import FormattedTextControl

        window = Window(FormattedTextControl(lambda: [("", "a\nb\nc")]))
        wrapped = _ShrinkWrap(window)
        dim = wrapped.preferred_height(80, 40)
        assert dim.preferred == 3
        assert dim.max == 3

    def test_flash_expires(self):
        ui = _make_ui(_FakeSession([]))
        ui.flash("blink", seconds=0.05)
        assert ui.flash_text() == "blink"
        time.sleep(0.1)
        assert ui.flash_text() is None

    def test_perimeter_border_varies_across_cells_and_sides(self, monkeypatch):
        from prompt_toolkit.formatted_text.utils import fragment_list_width

        monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
        ui = _make_ui(_FakeSession([]))
        idle_top = ui._border_row_fragments("top", 60)
        assert idle_top == [("class:frame.border", "╭" + ("─" * 58) + "╮")]

        ui.set_busy(True)
        ui._frame_width = 60
        ui._frame_inner_height = 3
        for side, corners in (("top", "╭╮"), ("bottom", "╰╯")):
            row = ui._border_row_fragments(side, 60)
            text = "".join(t for _s, t in row)
            assert fragment_list_width(row) == 60
            assert text[0] + text[-1] == corners
            assert len({s for s, _t in row}) > 5
        for side in ("left", "right"):
            column = ui._border_col_fragments(side, 3)
            assert [cell[0][1] for cell in column] == ["│"] * 3

    def test_top_border_shows_streaming_badge_when_stream_active(self, monkeypatch):
        from prompt_toolkit.formatted_text.utils import fragment_list_width

        monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
        ui = _make_ui(_FakeSession([]))
        ui.set_busy(True)

        def top(width):
            row = ui._border_row_fragments("top", width)
            assert fragment_list_width(row) == width
            return "".join(t for _s, t in row)

        with ui.stream_channels() as update:
            assert "streaming" not in top(80)
            update(answer="Here is the fix.")
            text = top(80)
            assert text[0] + text[-1] == "╭╮" and "streaming ·" in text
            assert "streaming" not in top(24)

    def test_prompt_message_pulses_when_busy_with_animations(self, monkeypatch):
        monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
        ui = _make_ui(_FakeSession([]))
        assert ui.prompt_message() == [("class:prompt", fmt.PROMPT_SYMBOL)]

        ui.set_busy(True)
        seen = set()
        for delta in (0.0, 0.3, 0.7, 1.1):
            ui._busy_since = time.monotonic() - delta
            ((style, symbol),) = ui.prompt_message()
            assert symbol == fmt.PROMPT_SYMBOL
            assert style.startswith("class:prompt.busy class:prompt.pulse.s")
            seen.add(style)
        assert len(seen) > 1

        monkeypatch.setattr(fmt, "animations_enabled", lambda: False)
        assert ui.prompt_message() == [("class:prompt.busy", fmt.PROMPT_SYMBOL)]

    def test_spinner_shows_phase_wave_prompt_and_timer(self, animated):
        slot = _SpinnerSlot(
            "Thinking (turn 1/5)", preview="refactor auth middleware", delay=4.0
        )
        first = _plain(slot.render(90, 5), 90)
        assert "Thinking (turn 1/5)" in first
        assert "refactor auth middleware" in first
        assert any(ch in first for ch in "▁▂▃▄▅▆▇█")

        slot.started = time.monotonic() - 4.5
        later = _plain(slot.render(90, 5), 90)
        assert "Reasoning (turn 1/5)" in later
        assert "refactor auth middleware" in later

    def test_prompt_preview_wins_over_decorations_when_narrow(self, animated):
        slot = _SpinnerSlot(
            "Thinking (turn 1/5)", preview="refactor auth middleware", delay=4.0
        )
        for width in (50, 55):
            rendered = _plain(slot.render(width, 5), width)
            assert "refactor auth middleware" in rendered
            assert not any(ch in rendered for ch in "▁▂▃▄▅▆▇█")
        rendered = _plain(slot.render(25, 5), 25)
        assert "refactor auth" in rendered and len(rendered) <= 25

        short = _SpinnerSlot("Thinking (turn 1/5)", preview="hello", delay=4.0)
        for width in range(15, 70):
            assert "hello" in _plain(short.render(width, 5), width), width

    def test_fallback_busy_bar_shows_when_no_slots_active(self, animated, monkeypatch):
        ui = _make_ui(_FakeSession([]))
        ui.set_busy(True)
        assert ui.live_visible() is False

        ui._busy_since = time.monotonic() - 0.5
        monkeypatch.setattr(fmt, "animations_enabled", lambda: False)
        assert ui.live_visible() is False
        monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
        assert ui.live_visible() is True
        assert "Thinking" in _lines_text(ui.live_lines(80, 24, 4))

        ui._submit("first queued")
        ui._submit("second queued")
        text = _lines_text(ui.live_lines(80, 24, 4, status_rows=2))
        assert "Thinking" in text and "first queued" in text
        assert "second queued" not in text

    def test_fallback_busy_bar_yields_to_editor_in_short_terminal(
        self, animated, monkeypatch, tmp_path
    ):
        def body(ui, draw):
            ui._session.default_buffer.reset(Document("typing here"))
            ui.set_busy(True)
            ui._busy_since = time.monotonic() - 1.0
            assert ui.live_visible() is False
            assert ui.live_lines(60, 4, 4) == []
            assert any("typing here" in row for row in draw())
            with ui.llm_spinner("Thinking"):
                assert ui.live_visible() is True
                assert any("typing here" in row for row in draw())

        _in_real_app(monkeypatch, tmp_path, 60, 4, body)

    def test_status_pane_tails_stream_to_allocated_height(
        self, animated, monkeypatch, tmp_path
    ):
        def body(ui, draw):
            draft = "\n".join(f"draft {i}" for i in range(1, 6))
            ui._session.default_buffer.reset(Document(draft))
            ui.set_busy(True)
            with ui.stream_channels() as update:
                update(answer="\n".join(f"line {i}" for i in range(10)))
                return draw()

        rows = _in_real_app(monkeypatch, tmp_path, 50, 9, body)
        assert "line 9" in rows[0] and "line 7" not in rows[0]
        for i in range(1, 6):
            assert any(f"draft {i}" in row for row in rows)

    def test_one_row_status_keeps_latest_answer_and_steering_first(
        self, animated, monkeypatch, tmp_path
    ):
        def body(ui, draw):
            ui._session.default_buffer.reset(Document("draft"))
            with ui.turn():
                with ui.stream_channels() as update:
                    update(
                        answer="earlier\nlatest answer", activity="tool args arrived"
                    )
                    answer_row = draw()[0]
                    assert ui.steer("fix first")
                    ui._submit("run later")
                    steered_rows = [draw()[0]]
                steered_rows.append(draw()[0])
            return answer_row, steered_rows

        answer_row, steered_rows = _in_real_app(monkeypatch, tmp_path, 45, 5, body)
        assert "latest answer" in answer_row
        assert "tool args arrived" not in answer_row
        for row in steered_rows:
            assert "next" in row and "fix first" in row
            assert "queued" not in row and "run later" not in row

    def test_empty_stream_slot_does_not_hide_queued_input(
        self, animated, monkeypatch, tmp_path
    ):
        def body(ui, draw):
            ui._session.default_buffer.reset(Document("draft"))
            with ui.turn(), ui.stream_channels():
                ui._submit("first queued")
                ui._submit("second queued")
                return draw()

        rows = _in_real_app(monkeypatch, tmp_path, 60, 6, body)
        assert "first queued" in rows[0]
        assert "second queued" in rows[1]

    def test_wrapped_placeholder_yields_to_stream_while_typed_wrap_keeps_priority(
        self, animated, monkeypatch, tmp_path
    ):
        def body(ui, draw):
            with ui.turn(), ui.stream_channels() as update:
                update(answer="\n".join(f"stream {i}" for i in range(10)))
                empty_rows = draw()
                ui._session.default_buffer.reset(Document("typed " * 10))
                return empty_rows, draw()

        empty_rows, typed_rows = _in_real_app(monkeypatch, tmp_path, 40, 5, body)
        assert "stream 9" in empty_rows[0]
        assert any("Enter queues" in row for row in empty_rows)
        assert not any("stream 9" in row for row in typed_rows)
        assert sum("typed" in row for row in typed_rows) == 2

    def test_unchanged_stream_is_wrapped_and_rendered_once(
        self, animated, monkeypatch, tmp_path
    ):
        import swival.repl_ui as repl_ui_mod

        calls = collections.Counter()

        def count(module, name):
            original = getattr(module, name)

            def counted(*args):
                calls[name] += 1
                return original(*args)

            monkeypatch.setattr(module, name, counted)

        count(fmt, "_wrap_to_content_rows")
        count(repl_ui_mod, "_render_ansi")
        paragraph = "Streaming words wrap cleanly across a narrow terminal. " * 20
        answer = "\n\n".join([paragraph] * 50) + "\nlast line"

        def body(ui, draw):
            # A one-line draft that wraps changes the height the status pane gets.
            ui._session.default_buffer.reset(Document("d" * 215))
            with ui.turn(), ui.stream_channels() as update:
                update(answer=answer)
                calls.clear()
                top = draw()[0]
                first = dict(calls)
                calls.clear()
                draw()
                return top, first, dict(calls)

        top, first, second = _in_real_app(monkeypatch, tmp_path, 50, 9, body)
        assert "last line" in top
        assert first == {"_wrap_to_content_rows": 1, "_render_ansi": 1}
        assert second == {}

    def test_graft_installs_border_controls_on_real_prompt_session(self, tmp_path):
        from prompt_toolkit.layout import Window
        from prompt_toolkit.layout.layout import walk

        ui = ReplUI(has_conversation=lambda: False)
        ui.build_session(
            history_path=str(tmp_path / ".swival" / "hist"), completer=None
        )
        sides = {
            c.content._side
            for c in walk(ui._session.app.layout.container)
            if isinstance(c, Window) and isinstance(c.content, _BorderControl)
        }
        assert sides == {"top", "bottom", "left", "right"}


# ---------------------------------------------------------------------------
# fmt integration
# ---------------------------------------------------------------------------


class _RecordingBackend:
    def __init__(self):
        self.calls = []

    def _cm(self, name, handle="handle"):
        @contextlib.contextmanager
        def cm(*args):
            self.calls.append((name, args))
            yield handle

        return cm

    def __getattr__(self, name):
        return self._cm(name)


class TestFmtBackend:
    @pytest.fixture
    def tty_console(self, monkeypatch):
        console = styled_console(io.StringIO())
        monkeypatch.setattr(fmt, "_console", console)
        yield console
        fmt.set_live_backend(None)

    def test_live_displays_delegate_to_backend(self, tty_console):
        backend = _RecordingBackend()
        fmt.set_live_backend(backend)
        with fmt.llm_spinner("Thinking (turn 1/2)") as dismiss:
            assert dismiss == "handle"
        with fmt.command_spinner("ls", 30):
            pass
        with fmt.step_spinner("step"):
            pass
        with fmt.input_marquee("text"):
            pass
        with fmt.input_marquee_then_spinner("text", "Thinking"):
            pass
        with fmt.stream_raw():
            pass
        with fmt.stream_channels():
            pass
        names = [name for name, _ in backend.calls]
        assert names == [
            "llm_spinner",
            "command_spinner",
            "step_spinner",
            "input_marquee",
            "input_marquee_then_spinner",
            "stream_raw",
            "stream_channels",
        ]
        assert backend.calls[1][1] == ("ls", 30)
        assert backend.calls[4][1] == ("text", "Thinking", 4.0)

    def test_suspend_live_parks_backend(self, tty_console):
        backend = _RecordingBackend()
        fmt.set_live_backend(backend)
        with fmt.suspend_live():
            pass
        assert backend.calls == [("suspend", ())]

    def test_no_backend_off_terminal(self, monkeypatch):
        console = Console(file=io.StringIO(), force_terminal=False, width=80)
        monkeypatch.setattr(fmt, "_console", console)
        backend = _RecordingBackend()
        fmt.set_live_backend(backend)
        try:
            with fmt.llm_spinner("x") as dismiss:
                dismiss()
        finally:
            fmt.set_live_backend(None)
        assert backend.calls == []

    def test_turn_header_static_with_backend(self, tty_console, monkeypatch):
        monkeypatch.setattr(fmt, "animations_enabled", lambda: True)
        animated = []
        monkeypatch.setattr(
            fmt, "_animate_turn_rule", lambda title: animated.append(title)
        )
        fmt.set_live_backend(_RecordingBackend())
        fmt.turn_header(1, 5, 100)
        assert animated == []
        assert "Turn 1/5" in tty_console.file.getvalue()

    def test_prompt_echo_indents_continuation_lines(self, tty_console):
        fmt.repl_prompt_echo("first\nsecond")
        out = Text.from_ansi(tty_console.file.getvalue()).plain
        assert "❯ first" in out
        assert "\n  second" in out

    def test_quiet_repl_drives_live_backend_without_subagent_leak(
        self, tty_console, monkeypatch, tmp_path
    ):
        from swival import agent
        from swival.thinking import ThinkingState
        from swival.todo import TodoState

        (tmp_path / "notes.txt").write_text("private notes")
        read_call = SimpleNamespace(
            id="tc1",
            function=SimpleNamespace(
                name="read_file", arguments='{"file_path": "notes.txt"}'
            ),
        )
        replies = iter(
            [
                SimpleNamespace(content=None, tool_calls=[read_call], role="assistant"),
                SimpleNamespace(content="ok", tool_calls=None, role="assistant"),
            ]
        )
        monkeypatch.setattr(agent, "call_llm", lambda *a, **kw: (next(replies), "stop"))
        backend = _RecordingBackend()
        fmt.set_live_backend(backend)

        loop_kw = dict(
            api_base="http://localhost:1234",
            model_id="m",
            max_turns=3,
            max_output_tokens=100,
            temperature=0.0,
            top_p=None,
            seed=None,
            context_length=4096,
            base_dir=str(tmp_path),
            thinking_state=ThinkingState(verbose=False),
            todo_state=TodoState(verbose=False),
            resolved_commands={},
            skills_catalog={},
            skill_read_roots=[],
            extra_write_roots=[],
            verbose=False,
            llm_kwargs={},
        )
        agent.run_agent_loop(
            [{"role": "user", "content": "hello"}],
            [],
            repl_input_text="hello",
            **loop_kw,
        )
        # The second turn waits with a plain spinner, so the file never scrolls by.
        assert [name for name, _ in backend.calls] == [
            "input_marquee_then_spinner",
            "llm_spinner",
        ]
        assert "private notes" not in repr(backend.calls)
        assert "Turn 1/" not in tty_console.file.getvalue()

        backend.calls.clear()
        replies = iter(
            [SimpleNamespace(content="ok", tool_calls=None, role="assistant")]
        )
        agent.run_agent_loop(
            [{"role": "user", "content": "sub"}],
            [],
            is_subagent=True,
            **loop_kw,
        )
        assert backend.calls == []


# ---------------------------------------------------------------------------
# Main-thread interrupt delivery
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="needs pthread_kill")
def test_interrupt_main_thread_breaks_blocking_wait():
    # A process started as a background job inherits SIGINT ignored, and
    # Python then never installs its default handler; pin it so the test
    # checks delivery, not the inherited disposition.
    prior = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        gate = threading.Event()
        interrupted = False
        threading.Timer(0.1, _interrupt_main_thread).start()
        try:
            gate.wait(timeout=5)
        except KeyboardInterrupt:
            interrupted = True
        assert interrupted
    finally:
        signal.signal(signal.SIGINT, prior)
