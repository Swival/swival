"""Interactive REPL front end.

The prompt lives on its own thread so the user can type the next message while
a turn is running on the main thread. Everything the agent prints during the
turn is routed above the prompt, and the transient displays (spinner, marquee,
streaming viewport, command progress) render inside the prompt layout instead
of a Rich Live region, which could not share the screen with a prompt below it.

The agent turn deliberately stays on the main thread: Python only runs signal
handlers there, and every Ctrl-C path in the agent relies on a real
KeyboardInterrupt landing in the middle of a blocking call.
"""

from __future__ import annotations

import collections
import contextlib
import contextvars
import io
import math
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.formatted_text.utils import fragment_list_width, split_lines
from prompt_toolkit.layout.containers import Container
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.dimension import Dimension
from rich.cells import cell_len
from rich.progress_bar import ProgressBar
from rich.spinner import Spinner
from rich.style import Style as RichStyle
from rich.table import Table
from rich.text import Text

from . import fmt
from ._msg import _trim_for_marquee
from .input_commands import EXIT_COMMANDS
from .input_dispatch import parse_input_line

_TICK_SECONDS = 1 / 20
_FLASH_SECONDS = 3.0
_INTERRUPT_DEBOUNCE = 0.5
_STREAM_MIN_ROWS = 3
_QUEUE_PREVIEW_CHARS = 60
_FALLBACK_BUSY_DELAY = 0.08
# Grace period for the UI thread to hand the terminal back. Only a thread
# stuck inside prompt_toolkit can exhaust it; one that exits releases the wait.
_PARK_TIMEOUT = 10.0

_IDLE_PLACEHOLDER = "Ask anything.  / commands  @ files  ! shell  Shift+Enter newline"
_BUSY_PLACEHOLDER = (
    "Enter queues the next message, Alt+Enter runs it after this step.  "
    "Ctrl-C interrupts."
)
_CONTINUATION = "  "
_BORDER_STEPS = 48
_BORDER_CYCLE_SECONDS = 2.6
_PROMPT_PULSE_STEPS = 16
_PROMPT_PULSE_SECONDS = 1.8
_WAVE_BLOCKS = "▁▂▃▄▅▆▇█"

_COMET_KEYFRAMES: list[tuple[float, tuple[int, int, int]]] = [
    (0.00, (214, 255, 248)),
    (0.05, (32, 252, 214)),
    (0.14, (0, 177, 255)),
    (0.24, (77, 96, 255)),
    (0.35, (176, 79, 255)),
    (0.45, (240, 68, 184)),
    (0.56, (92, 82, 126)),
    (0.68, (64, 132, 184)),
    (0.82, (82, 86, 112)),
    (0.95, (118, 214, 236)),
    (1.00, (214, 255, 248)),
]

_PROMPT_PULSE_STOPS: list[tuple[int, int, int]] = [
    (255, 204, 92),
    (255, 118, 158),
    (32, 252, 214),
    (0, 190, 255),
    (255, 204, 92),
]

_REPL_SHIFT_ENTER_SEQUENCES = ("\x1b[27;2;13~", "\x1b[13;2u")
# Alt+Enter and Ctrl+Enter as some terminals report them, read as Esc then Enter
_REPL_STEER_SEQUENCES = (
    "\x1b[13;3u",
    "\x1b[27;3;13~",
    "\x1b[13;5u",
    "\x1b[27;5;13~",
)


def _sample_keyframes(
    keyframes: list[tuple[float, tuple[int, int, int]]], t: float
) -> tuple[int, int, int]:
    t = t % 1.0
    for i in range(len(keyframes) - 1):
        p0, c0 = keyframes[i]
        p1, c1 = keyframes[i + 1]
        if t <= p1:
            span = max(p1 - p0, 1e-6)
            local = (t - p0) / span
            return (
                int(c0[0] + (c1[0] - c0[0]) * local),
                int(c0[1] + (c1[1] - c0[1]) * local),
                int(c0[2] + (c1[2] - c0[2]) * local),
            )
    return keyframes[-1][1]


def _border_palette() -> dict:
    """Style classes for the colors running around the border and the pulsing prompt symbol.

    With every color in one constant Style, animating is just a matter of swapping class names, which prompt_toolkit redraws cell by cell.
    Swapping Style objects instead would make it repaint the whole prompt on every frame.
    """
    palette = {}
    for step in range(_BORDER_STEPS):
        r, g, b = _sample_keyframes(_COMET_KEYFRAMES, step / _BORDER_STEPS)
        bold = " bold" if step <= 2 or step >= _BORDER_STEPS - 1 else ""
        palette[f"frame.border.s{step}"] = f"#{r:02x}{g:02x}{b:02x}{bold}"
    for step in range(_PROMPT_PULSE_STEPS):
        r, g, b = fmt._lerp_color(
            _PROMPT_PULSE_STOPS, step / max(_PROMPT_PULSE_STEPS - 1, 1)
        )
        palette[f"prompt.pulse.s{step}"] = f"bold #{r:02x}{g:02x}{b:02x}"
    return palette


_BORDER_CLASSES = tuple(
    f"class:frame.border class:frame.border.s{step}" for step in range(_BORDER_STEPS)
)


def _border_class(u: float) -> str:
    """Style for a border cell at position *u*, from 0 to 1, in the color cycle."""
    return _BORDER_CLASSES[min(int(u * _BORDER_STEPS), _BORDER_STEPS - 1)]


_BASE_STYLE = {
    "": "",
    "prompt": "bold ansigreen",
    "prompt.busy": "bold ansiyellow",
    "placeholder": "italic #6c7086",
    "frame.border": "#585b70",
    "frame.badge": "#a6adc8",
    "bottom-toolbar": "noreverse",
    "bottom-toolbar.text": "#6c7086",
    "bottom-toolbar.key": "bold ansiyellow",
    "bottom-toolbar.model": "ansicyan",
    "bottom-toolbar.tip": "italic #6c7086",
    "bottom-toolbar.flash": "bold ansicyan",
    "bottom-toolbar.sep": "#45475a",
    "queued.label": "bold ansiyellow",
    "queued.text": "#a6adc8",
    "next.label": "bold ansicyan",
    "next.text": "#cdd6f4",
    "completion-menu": "bg:#1e1e2e #cdd6f4",
    "completion-menu.completion.current": "bg:#585b70 #ffffff bold",
    "completion-menu.meta.completion": "bg:#1e1e2e #6c7086",
    "completion-menu.meta.completion.current": "bg:#585b70 #cdd6f4",
    "scrollbar.background": "bg:#313244",
    "scrollbar.button": "bg:#585b70",
    **_border_palette(),
}


def _repl_key_bindings(ui: "ReplUI | None" = None):
    """Enter submits, Shift+Enter and Ctrl-J insert a newline, Alt+Enter runs the line after the current step, and Ctrl-C depends on whether a turn is running.

    Without a ``ui`` (tests), Alt+Enter is Enter and Ctrl-C aborts.
    """
    from prompt_toolkit.enums import DEFAULT_BUFFER
    from prompt_toolkit.filters import has_focus
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys

    for sequence in _REPL_SHIFT_ENTER_SEQUENCES:
        ANSI_SEQUENCES[sequence] = Keys.ControlM
    for sequence in _REPL_STEER_SEQUENCES:
        ANSI_SEQUENCES[sequence] = (Keys.Escape, Keys.ControlM)

    kb = KeyBindings()

    @kb.add("c-j")
    def _insert_newline(event):
        event.current_buffer.insert_text("\n")

    @kb.add("c-m")
    def _insert_newline_or_accept(event):
        if event.data in _REPL_SHIFT_ENTER_SEQUENCES:
            event.current_buffer.insert_text("\n")
        else:
            event.current_buffer.validate_and_handle()

    # Most terminals send Alt+Enter as Esc then Enter.
    # Not in Ctrl-R search, where the buffer holds the search query.
    @kb.add("escape", "enter", filter=has_focus(DEFAULT_BUFFER))
    def _steer(event):
        buffer = event.current_buffer
        if ui is not None and ui.steer(buffer.text):
            buffer.reset(append_to_history=True)
        else:
            buffer.validate_and_handle()

    @kb.add("c-c")
    def _interrupt_or_abort(event):
        if ui is not None and ui.busy:
            ui.interrupt_turn()
        else:
            event.app.exit(exception=KeyboardInterrupt(), style="class:aborting")

    return kb


class _Leave:
    """Result the prompt returns when the main thread asked it to step aside,
    either for good (stop) or until a nested prompt is done (suspend)."""


@dataclass
class ReplEvent:
    """Something the user did that the main loop must act on."""

    kind: str  # "line" or "exit"
    text: str = ""
    # Submitted while a turn was running: shown above the input until it
    # runs, handed back to the editor if the turn is interrupted.
    queued: bool = False
    handoff: bool = False


def _interrupt_main_thread() -> None:
    """Deliver SIGINT to the main thread, the way the tty used to."""
    main = threading.main_thread()
    pthread_kill = getattr(signal, "pthread_kill", None)
    if pthread_kill is not None and main.ident is not None:
        pthread_kill(main.ident, signal.SIGINT)
        return
    import _thread

    _thread.interrupt_main()


def _is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _is_exit_command(text: str) -> bool:
    return parse_input_line(text).cmd in EXIT_COMMANDS


def _stack(first: str, rest: str | None) -> str:
    return "\n\n".join(part for part in (first, rest) if part)


def _preview(text: str, limit: int = _QUEUE_PREVIEW_CHARS) -> str:
    return _trim_for_marquee(" ".join(text.split()), limit)


class _StreamProxy:
    """File-like stand-in for stdout/stderr while the prompt is on screen."""

    def __init__(self, router: "_OutputRouter", channel: str, target) -> None:
        self._router = router
        self._channel = channel
        self._target = target

    def write(self, data) -> int:
        if not isinstance(data, str):
            data = str(data)
        self._router.write(self._channel, data)
        return len(data)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._router.nudge()

    def isatty(self) -> bool:
        return _is_tty(self._target)

    def fileno(self) -> int:
        return self._target.fileno()

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._target, "encoding", "utf-8")

    @property
    def errors(self) -> str:
        return getattr(self._target, "errors", "strict")

    @property
    def line_buffering(self) -> bool:
        return True


class _OutputRouter:
    """Collects writes from any thread and emits them above the prompt.

    Complete lines are printed through prompt_toolkit's ``run_in_terminal``
    while a prompt is active, so the prompt is erased, the text is written and
    the prompt is drawn again below it. A line without its newline waits,
    because a redraw starting in the middle of a line would misplace the
    prompt. When no prompt is active the text goes straight to the real
    streams, under the same lock the prompt takes before its first draw, so
    the two can never interleave.

    prompt_toolkit's own ``patch_stdout`` is not used because it keeps one
    flush thread per stream (stdout and stderr could reorder), flushes on a
    fixed 0.2s cadence, and gives the rest of the front end no handle on the
    running application's loop and context, which this class also provides.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._targets: dict[str, object] = {}
        self._pending: list[tuple[str, str]] = []
        self._partial: dict[str, str] = {}
        self._app = None
        self._loop = None
        self._context: contextvars.Context | None = None
        self._scheduled = False

    def set_target(self, channel: str, stream) -> None:
        with self._lock:
            self._targets[channel] = stream

    @property
    def app(self):
        """The prompt_toolkit application currently on screen, if any."""
        return self._app

    def prompt_started(self, app, loop, context) -> None:
        with self._lock:
            self._app = app
            self._loop = loop
            self._context = context

    def prompt_finished(self) -> None:
        with self._lock:
            self._app = None
            self._loop = None
            self._context = None
            self._scheduled = False
            self._release_partials_locked()
            self._drain_locked()

    def call_in_prompt(self, fn) -> bool:
        """Run ``fn`` on the prompt's event loop. False when no prompt is up."""
        with self._lock:
            loop, context = self._loop, self._context
        if loop is None:
            return False
        try:
            loop.call_soon_threadsafe(fn, context=context)
        except RuntimeError:
            return False
        return True

    def write(self, channel: str, data: str) -> None:
        if not data:
            return
        with self._lock:
            buffered = self._partial.get(channel, "") + data
            if self._app is None:
                # No prompt below the cursor, so partial lines can go out as is.
                self._pending.append((channel, buffered))
                self._partial[channel] = ""
                self._drain_locked()
                return
            head, sep, tail = buffered.rpartition("\n")
            if sep:
                self._pending.append((channel, head + sep))
                self._partial[channel] = tail
            else:
                self._partial[channel] = buffered
            if not self._pending:
                return
        self.nudge()

    def nudge(self) -> None:
        with self._lock:
            if not self._pending:
                return
            if self._app is None:
                self._drain_locked()
                return
            if self._scheduled:
                return
            self._scheduled = True
        if not self.call_in_prompt(self._drain_in_loop):
            # The loop closed under us; prompt_finished() drains what is left.
            with self._lock:
                self._scheduled = False

    def _drain_in_loop(self) -> None:
        from prompt_toolkit.application import run_in_terminal
        from prompt_toolkit.application.current import get_app_or_none

        with self._lock:
            self._scheduled = False
        app = get_app_or_none()
        if app is None or not app.is_running:
            self._drain()
            return
        run_in_terminal(self._drain, in_executor=False)

    def flush_partial(self) -> None:
        """Push incomplete lines out, for hand-offs where nothing more comes."""
        with self._lock:
            self._release_partials_locked()
            self._drain_locked()

    def _release_partials_locked(self) -> None:
        for channel, text in list(self._partial.items()):
            if text:
                self._pending.append((channel, text))
            self._partial[channel] = ""

    def _drain(self) -> None:
        with self._lock:
            self._drain_locked()

    def _drain_locked(self) -> None:
        if not self._pending:
            return
        chunks, self._pending = self._pending, []
        touched = []
        for channel, text in chunks:
            stream = self._targets.get(channel)
            if stream is None:
                continue
            try:
                stream.write(text)
            except Exception:
                continue
            if stream not in touched:
                touched.append(stream)
        for stream in touched:
            try:
                stream.flush()
            except Exception:
                pass


def _spinner_frame(name: str, style: str | RichStyle, elapsed: float) -> Text:
    """The spinner glyph for ``elapsed`` seconds into a slot's life.

    Rich anchors a Spinner's animation clock on the first ``render()`` call,
    so a Spinner built fresh for every redraw would always show frame zero.
    Pinning the clock at zero makes the frame a pure function of ``elapsed``.
    """
    spinner = Spinner(name, style=style, speed=1.8)
    spinner.start_time = 0.0
    return spinner.render(elapsed)


def _spinner_style(elapsed: float, plain: str, animated: bool) -> str | RichStyle:
    return fmt.glow_style(elapsed * 0.45, bold=True) if animated else plain


def _append_shimmer(text: Text, label: str, elapsed: float) -> None:
    fmt._append_glow(
        text,
        label,
        spread=0.45,
        shift=-elapsed * 0.35,
        band=((elapsed / 1.6) % 1.0) * (len(label) + 10) - 5.0,
        radius=4.5,
    )


def _append_wave(text: Text, elapsed: float, length: int) -> None:
    span = max(length - 1, 1)
    for i in range(length):
        v = (
            0.52 * math.sin(elapsed * 6.2 - i * 0.65)
            + 0.33 * math.sin(elapsed * 3.7 + i * 0.45)
            + 0.15 * math.cos(elapsed * 9.1 - i * 1.1)
        )
        norm = max(0.0, min(1.0, (v + 1.0) * 0.5))
        idx = min(int(norm * len(_WAVE_BLOCKS)), len(_WAVE_BLOCKS) - 1)
        style = fmt.glow_style((i / span) * 0.65 - elapsed * 0.4, norm * norm * 0.5)
        text.append(_WAVE_BLOCKS[idx], style=style)


def _append_preview_ticker(
    text: Text,
    preview: str,
    elapsed: float,
    max_cells: int,
    *,
    prominent: bool,
    animated: bool,
) -> None:
    """Append the prompt preview, scrolling it when animated and it doesn't fit."""
    if not preview or max_cells < 1:
        return
    if cell_len(preview) <= max_cells:
        visible = preview
    elif animated:
        # Hold still for a moment so the start of the prompt can be read.
        scroll_t = max(0.0, elapsed - 0.6)
        offset = int(scroll_t / fmt.MARQUEE_FRAME_SECONDS)
        visible = fmt._marquee_window(preview, offset, max_cells)
    elif max_cells == 1:
        visible = fmt._clip_cells(preview, 1)
    else:
        visible = fmt._clip_cells(preview, max_cells - 1) + "…"

    if prominent and animated:
        fmt._append_glow(
            text,
            visible,
            spread=0.35,
            shift=0.08,
            band=((elapsed / 2.0) % 1.0) * (len(visible) + 14) - 7.0,
            radius=6.0,
            base=0.25,
            gain=0.65,
            bold_above=0.5,
        )
    else:
        text.append(visible, style="dim")


def _activity_bar(
    name: str,
    style: str,
    desc: str,
    elapsed: float,
    width: int,
    *,
    preview: str = "",
    preview_prominent: bool = False,
) -> Text:
    """One status line: spinner, label, a small wave, the prompt preview, and the timer on the right.

    When a prominent preview runs out of room, the label's parenthesized tail goes first, then the timer, then the label itself.
    """
    animated = fmt.animations_enabled()
    preview_cells = cell_len(preview)
    min_preview = min(preview_cells, 14 if preview_prominent else 6)
    timer = fmt.format_duration(elapsed)
    reserve = len(timer) + (3 if width < 60 else 4)
    head, paren, rest = desc.partition(" (")
    tail = paren + rest
    show_desc = show_timer = True

    if preview and preview_prominent:
        if tail and width - 5 - cell_len(desc) - reserve < 3 + min(preview_cells, 24):
            tail = ""
        room = width - 5 - cell_len(head) - 3 - min_preview
        if room < reserve:
            show_timer, reserve = False, 0
            show_desc = room >= 0

    text = Text("  ", no_wrap=True)
    spin_style = _spinner_style(elapsed, style, animated)
    text.append_text(_spinner_frame(name, spin_style, elapsed))
    text.append("  ")

    if show_desc:
        if animated:
            _append_shimmer(text, head, elapsed)
            if tail:
                text.append(tail, style="dim")
        else:
            text.append(head + tail, style=style)

    avail = width - text.cell_len - reserve
    if not show_desc:
        _append_preview_ticker(
            text,
            preview,
            elapsed,
            max(avail, 1),
            prominent=preview_prominent,
            animated=animated,
        )
        return text

    preview_reserve = 5 + min(preview_cells, 28) if preview else 0
    wave_budget = avail - preview_reserve
    if animated and wave_budget >= 12:
        wave_len = 10 if wave_budget >= 16 else 8
        text.append("  ")
        _append_wave(text, elapsed, wave_len)
        avail -= wave_len + 2

    if preview and avail >= 3 + min_preview:
        sep = "  ·  " if avail >= 5 + min_preview + 6 else " · "
        text.append(sep, style="dim")
        _append_preview_ticker(
            text,
            preview,
            elapsed,
            avail - len(sep),
            prominent=preview_prominent,
            animated=animated,
        )

    if not show_timer:
        return text

    used = text.cell_len
    right_pad = 1 if width < 60 else 2
    if width >= used + len(timer) + right_pad + 2:
        text.append(" " * (width - used - len(timer) - right_pad))
        text.append(timer, style="dim")
    else:
        text.append(f"  {timer}", style="dim")
    return text


def _ansi_lines(renderable, width: int) -> list[list[tuple[str, str]]]:
    """Render to prompt_toolkit lines, or to nothing when the result is blank."""
    ansi = _render_ansi(renderable, width)
    lines = list(split_lines(ANSI(ansi).__pt_formatted_text__())) if ansi else []
    return lines if any(t for line in lines for _, t in line) else []


class _Slot:
    """One transient display shown in the status region above the input."""

    def __init__(self) -> None:
        self.started = time.monotonic()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def has_content(self) -> bool:
        return True

    def line_count(self, width: int, budget: int) -> int:
        return 1

    def render(self, width: int, budget: int):
        raise NotImplementedError

    def render_lines(self, width: int, budget: int) -> list[list[tuple[str, str]]]:
        renderable = self.render(width, budget)
        return [] if renderable is None else _ansi_lines(renderable, width)


class _SpinnerSlot(_Slot):
    """Spinner with the phase verbs of ``fmt.llm_spinner``, optionally followed by the prompt.

    The prompt preview stands out for the first ``delay`` seconds, then fades into the background.
    """

    def __init__(self, label: str, preview: str = "", delay: float = 0.0) -> None:
        super().__init__()
        self.initial_desc, self.suffix = fmt.split_spinner_label(label)
        self.preview = " ".join(preview.split())
        self.delay = delay

    def render(self, width: int, budget: int):
        elapsed = self.elapsed
        index, name, style, verb = fmt.spinner_phase(elapsed)
        desc = self.initial_desc if index == 0 else f"{verb}{self.suffix}"
        return _activity_bar(
            name,
            style,
            desc,
            elapsed,
            width,
            preview=self.preview,
            preview_prominent=elapsed < self.delay,
        )


class _StepSlot(_Slot):
    """Spinner whose label can be replaced from worker threads."""

    def __init__(self, label: str) -> None:
        super().__init__()
        self.label = label

    def update(self, text: str) -> None:
        self.label = text

    def render(self, width: int, budget: int):
        return _activity_bar("dots", "cyan", self.label, self.elapsed, width)


class _CommandSlot(_Slot):
    """Command progress: a bar filling toward the timeout, or a plain spinner."""

    def __init__(self, label: str, timeout: float | None) -> None:
        super().__init__()
        self.label = fmt.command_label(label)
        self.timeout = timeout if timeout and timeout > 0 else None

    def render(self, width: int, budget: int):
        animated = fmt.animations_enabled()
        if animated:
            label_text = Text(no_wrap=True)
            _append_shimmer(label_text, "Running", self.elapsed)
            label_text.append(f" {self.label}", style="cyan")
        else:
            label_text = Text(f"Running {self.label}", style="cyan")

        spin_style = _spinner_style(self.elapsed, "cyan", animated)
        grid = Table.grid(padding=(0, 1))
        cells = [
            Text("  ").append_text(_spinner_frame("dots", spin_style, self.elapsed)),
            label_text,
        ]
        if self.timeout is not None:
            done = min(self.elapsed, self.timeout)
            cells.append(
                ProgressBar(
                    total=self.timeout,
                    completed=done,
                    width=30,
                    complete_style="cyan",
                    finished_style="bright_green",
                )
            )
            cells.append(
                Text(f"{int(done * 100 / self.timeout):3d}% of timeout", style="dim")
            )
        cells.append(Text(fmt.format_duration(self.elapsed), style="dim"))
        for _ in cells:
            grid.add_column(no_wrap=True)
        grid.add_row(*cells)
        return grid


class _MarqueeSlot(_Slot):
    """Scrolling marquee of the prompt."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def render(self, width: int, budget: int):
        offset = int(self.elapsed / fmt.MARQUEE_FRAME_SECONDS)
        return fmt._input_marquee_text(self.text, offset, width)


class _StreamSlot(_Slot):
    """Live tail of the streamed reply, sized to the space above the input."""

    def __init__(self) -> None:
        super().__init__()
        self._channels: tuple[str, str, str] | None = None
        self._wrapped: dict[int, tuple[str, int, list[str]]] = {}
        self._lines_cache: tuple[tuple, list] | None = None

    def update(self, reasoning: str = "", answer: str = "", activity: str = "") -> None:
        if reasoning.strip() or answer.strip() or activity.strip():
            self._channels = (reasoning, answer, activity)
        else:
            self._channels = None

    def has_content(self) -> bool:
        return self._channels is not None

    # update() runs on the agent thread, so each drawing method reads the channels once and sticks to that copy.

    def line_count(self, width: int, budget: int) -> int:
        channels = self._channels
        if channels is None:
            return 0
        plain = self._compose(channels, width, budget).plain
        return plain.count("\n") + 1 if plain else 0

    def _rows(self, channel: int, text: str, inner_width: int) -> list[str]:
        # Long replies are costly to wrap, and most redraws see the same text.
        cached = self._wrapped.get(channel)
        if cached is not None and cached[1] == inner_width and cached[0] == text:
            return cached[2]
        rows = fmt._wrap_to_content_rows(text, inner_width) if text.strip() else []
        self._wrapped[channel] = (text, inner_width, rows)
        return rows

    def _compose(self, channels: tuple[str, str, str], width: int, budget: int) -> Text:
        inner = max(width - 2, 1)
        rows = [self._rows(i, text, inner) for i, text in enumerate(channels)]
        return fmt.compose_stream_rows(*rows, budget)

    def render(self, width: int, budget: int):
        channels = self._channels
        return None if channels is None else self._compose(channels, width, budget)

    def render_lines(self, width: int, budget: int) -> list[list[tuple[str, str]]]:
        # Rendering a long tail is costly, so reuse it until something visible changes.
        channels = self._channels
        if channels is None:
            return []
        console = fmt._console
        key = (channels, width, max(budget, 1), console.no_color, console.color_system)
        if self._lines_cache is None or self._lines_cache[0] != key:
            rendered = _ansi_lines(self._compose(channels, width, budget), width)
            self._lines_cache = (key, rendered)
        return self._lines_cache[1]


def _slot_budget(
    rows: int, input_rows: int, pending: int, cap: int | None = None
) -> int:
    """How many rows a slot may draw, given what the input and the pending lines already take."""
    desired = max(rows - input_rows - pending - 4, _STREAM_MIN_ROWS)
    if cap is None:
        if rows <= input_rows:
            return desired
        cap = rows - input_rows - pending
    return min(desired, max(cap, 1))


class ReplUI:
    """Owns the terminal for an interactive session.

    Build the prompt with :meth:`build_session` (or pass a scripted stand-in
    as ``session``), call :meth:`start`, then pull :class:`ReplEvent` objects
    with :meth:`next_event` from the main thread and run each turn inside
    :meth:`turn` so Ctrl-C and queueing know a turn is running.

    The instance doubles as the live backend for ``fmt``: the spinner,
    marquee, stream and command displays become slots in the status region.
    """

    def __init__(
        self,
        session=None,
        *,
        has_conversation: Callable[[], bool],
        toolbar_fragments: Callable[[], list] | None = None,
    ) -> None:
        self._session = session
        self._has_conversation = has_conversation
        self._toolbar_fragments = toolbar_fragments

        self._router = _OutputRouter()
        self._original_streams: dict[str, object] = {}

        self._inbox: collections.deque[ReplEvent] = collections.deque()
        self._inbox_cv = threading.Condition()
        # Both under _inbox_cv: lines typed with Alt+Enter, and whether a turn is running.
        self._next: list[str] = []
        self._turn_active = False

        self._lock = threading.Lock()
        self._slots: list[_Slot] = []
        self._busy = False
        self._busy_since = 0.0
        self._flash: tuple[str, float] | None = None
        self._ctrl_c_armed = False
        self._last_interrupt = 0.0
        self._frame_width = 80
        self._frame_inner_height = 1

        self._stopping = False
        self._suspend_count = 0
        self._park_cv = threading.Condition()
        self._parked = threading.Event()
        self._saved_document = None
        # Lines sent back to the editor, under _lock until a prompt takes them.
        self._recalled: str | None = None

        self._thread: threading.Thread | None = None
        self._ticker: threading.Thread | None = None
        self._wake = threading.Event()

    def build_session(self, *, history_path: str, completer) -> None:
        """Create the prompt session and graft the status region onto it.

        The prompt_toolkit pieces are imported here rather than at module
        level so tests can substitute scripted stand-ins for them.
        """
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.styles import Style
        from prompt_toolkit.widgets.base import Border

        class _SafeFileHistory(FileHistory):
            def store_string(self, string: str) -> None:
                os.makedirs(os.path.dirname(self.filename), exist_ok=True)
                super().store_string(string)

        os.makedirs(os.path.dirname(history_path), exist_ok=True)

        saved = (
            Border.HORIZONTAL,
            Border.VERTICAL,
            Border.TOP_LEFT,
            Border.TOP_RIGHT,
            Border.BOTTOM_LEFT,
            Border.BOTTOM_RIGHT,
        )
        Border.HORIZONTAL = "─"
        Border.VERTICAL = "│"
        Border.TOP_LEFT = "╭"
        Border.TOP_RIGHT = "╮"
        Border.BOTTOM_LEFT = "╰"
        Border.BOTTOM_RIGHT = "╯"
        try:
            session = PromptSession(
                history=_SafeFileHistory(history_path),
                enable_history_search=True,
                style=Style.from_dict(_BASE_STYLE),
                completer=completer,
                complete_while_typing=False,
                key_bindings=_repl_key_bindings(self),
                prompt_continuation=_CONTINUATION,
                mouse_support=False,
                show_frame=True,
                erase_when_done=True,
                placeholder=self._placeholder_fragments,
                bottom_toolbar=self.toolbar,
            )
        finally:
            (
                Border.HORIZONTAL,
                Border.VERTICAL,
                Border.TOP_LEFT,
                Border.TOP_RIGHT,
                Border.BOTTOM_LEFT,
                Border.BOTTOM_RIGHT,
            ) = saved

        self._session = session
        self._graft_status_region(session)

    def _graft_status_region(self, session) -> None:
        """Put the live status window above the framed input of a real app, and swap the frame's borders for animated ones."""
        from prompt_toolkit.filters import Condition
        from prompt_toolkit.layout import (
            ConditionalContainer,
            HSplit,
            Layout,
            VSplit,
            Window,
        )
        from prompt_toolkit.layout.layout import walk

        app = getattr(session, "app", None)
        layout = getattr(app, "layout", None)
        if not isinstance(layout, Layout):
            return

        def border(side: str) -> Window:
            if side in ("top", "bottom"):
                return Window(
                    _BorderControl(self, side),
                    height=1,
                    dont_extend_height=True,
                    wrap_lines=False,
                )
            return Window(
                _BorderControl(self, side),
                width=1,
                dont_extend_width=True,
                wrap_lines=False,
            )

        for container in walk(layout.container):
            # If the frame isn't laid out the way we expect, the border still changes color, just all at once.
            if (
                isinstance(container, Window)
                and container.style == "class:frame.border"
            ):
                container.style = self._border_style
            if (
                isinstance(container, HSplit)
                and isinstance(getattr(container, "style", None), str)
                and container.style.startswith("class:frame")
                and len(container.children) == 3
            ):
                mid = container.children[1]
                if isinstance(mid, VSplit) and len(mid.children) >= 3:
                    container.children[0] = border("top")
                    container.children[2] = border("bottom")
                    mid.children[0] = border("left")
                    mid.children[-1] = border("right")
        status = Window(
            _StatusControl(self),
            height=Dimension(min=0),
            dont_extend_height=True,
            wrap_lines=False,
        )
        root = HSplit(
            [
                ConditionalContainer(status, Condition(self.live_visible)),
                _ShrinkWrap(layout.container, ui=self),
            ]
        )
        app.layout = Layout(root, focused_element=layout.current_window)
        app.min_redraw_interval = 0.02

    def _app(self):
        return getattr(self._session, "app", None)

    def _buffer(self):
        return getattr(self._session, "default_buffer", None)

    def _terminal_size(self) -> tuple[int, int] | None:
        try:
            size = self._app().output.get_size()
            return int(size.columns), int(size.rows)
        except Exception:
            return None

    def _border_style(self) -> str:
        phase = self.border_phase()
        return "class:frame.border" if phase is None else _border_class(phase)

    def _has_active_stream(self) -> bool:
        return any(
            isinstance(slot, _StreamSlot) and slot.has_content()
            for slot in self.slots()
        )

    def _border_row_fragments(self, side: str, width: int) -> list[tuple[str, str]]:
        if width <= 0:
            return []
        left_c, right_c = ("╭", "╮") if side == "top" else ("╰", "╯")
        if width == 1:
            return [(self._border_style(), left_c)]
        phase = self.border_phase()
        if phase is None:
            return [("class:frame.border", left_c + ("─" * (width - 2)) + right_c)]

        # Cells are numbered clockwise from the top-left corner, so the colors run around the box.
        h = self._frame_inner_height
        perimeter = 2 * width + 2 * h

        def rail(start: int, end: int) -> list[tuple[str, str]]:
            out: list[tuple[str, str]] = []
            for x in range(start, end):
                ch = left_c if x == 0 else (right_c if x == width - 1 else "─")
                pos = x if side == "top" else width + h + (width - 1 - x)
                cls = _border_class((phase - pos / perimeter) % 1.0)
                if out and out[-1][0] == cls:
                    out[-1] = (cls, out[-1][1] + ch)
                else:
                    out.append((cls, ch))
            return out

        if side == "top" and width >= 38 and self._has_active_stream():
            elapsed = max(0.0, time.monotonic() - self._busy_since)
            label = f"streaming · {fmt.format_duration(elapsed)} "
            badge_end = width - 3
            badge_start = badge_end - 3 - len(label)
            return [
                *rail(0, badge_start),
                (_border_class(phase), " • "),
                ("class:frame.badge", label),
                *rail(badge_end, width),
            ]

        return rail(0, width)

    def _border_col_fragments(
        self, side: str, height: int
    ) -> list[list[tuple[str, str]]]:
        phase = self.border_phase()
        if phase is None:
            return [[("class:frame.border", "│")]] * height
        w = self._frame_width
        perimeter = 2 * w + 2 * height
        rows: list[list[tuple[str, str]]] = []
        for y in range(height):
            pos = (w + y) if side == "right" else (2 * w + height + (height - 1 - y))
            rows.append([(_border_class((phase - pos / perimeter) % 1.0), "│")])
        return rows

    def _placeholder_fragments(self) -> list:
        return [("class:placeholder", self.placeholder())]

    def prompt_message(self) -> list:
        phase = self._busy_phase(_PROMPT_PULSE_SECONDS)
        if phase is None:
            return [(self.prompt_style(), fmt.PROMPT_SYMBOL)]
        step = min(int(phase * _PROMPT_PULSE_STEPS), _PROMPT_PULSE_STEPS - 1)
        return [(f"class:prompt.busy class:prompt.pulse.s{step}", fmt.PROMPT_SYMBOL)]

    def _has_input_text(self) -> bool:
        buf = self._buffer()
        if buf is None:
            return False
        if getattr(buf, "complete_state", None) is not None:
            return True
        return bool(getattr(buf, "text", ""))

    def _input_rows(self) -> int:
        try:
            return self._buffer().document.line_count + 3
        except Exception:
            return 4

    def _pending_lines(self) -> list[tuple[str, int, str]]:
        with self._inbox_cv:
            steering = list(self._next)
        return [("next", i, line) for i, line in enumerate(steering)] + [
            ("queued", i, line) for i, line in enumerate(self.queued)
        ]

    def live_line_count(self, width: int) -> int:
        """How many rows the status region would like to have."""
        _, rows = self._terminal_size() or (80, 24)
        input_rows = self._input_rows()
        slots = self.slots()
        shown = [slot for slot in slots if slot.has_content()]
        if not slots and (fallback := self._fallback_slot(rows, input_rows)):
            shown = [fallback]
        pending = len(self._pending_lines())
        budget = _slot_budget(rows, input_rows, pending)
        count = pending
        for slot in shown:
            try:
                count += slot.line_count(width, budget)
            except Exception:
                continue
        return count

    def toolbar(self) -> list:
        """Bottom toolbar: a flash message when one is active, otherwise the
        contextual fragments supplied by the caller, with key hints on the
        right when there is room for them."""
        flash = self.flash_text()
        if flash is not None:
            fragments = [("class:bottom-toolbar.flash", f"  {flash}")]
        elif self._toolbar_fragments is None:
            fragments = []
        else:
            try:
                fragments = list(self._toolbar_fragments())
            except Exception:
                fragments = []
        hint = (
            "Enter queues · Alt+Enter next · ^C interrupts"
            if self._busy
            else "^R history · Tab complete"
        )
        size = self._terminal_size()
        return _with_right_hint(fragments, hint, size[0] if size else None)

    def start(self) -> None:
        self._install_proxies()
        fmt.set_live_backend(self)
        self._thread = threading.Thread(
            target=self._run, name="swival-repl-ui", daemon=True
        )
        self._thread.start()
        self._ticker = threading.Thread(
            target=self._tick, name="swival-repl-tick", daemon=True
        )
        self._ticker.start()

    def stop(self) -> None:
        self._stopping = True
        with self._park_cv:
            self._park_cv.notify_all()
        self._park_ui_thread("did not stop")
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1)
        if self._ticker is not None:
            self._ticker.join(timeout=1)
        fmt.set_live_backend(None)

    def _park_ui_thread(self, what: str) -> None:
        """Make the UI thread leave the prompt and hand the terminal back."""
        self._exit_prompt()
        if self._thread is not None and self._thread.is_alive():
            if not self._parked.wait(timeout=_PARK_TIMEOUT):
                self._warn_stuck(what)
        self._uninstall_proxies()

    def _warn_stuck(self, what: str) -> None:
        """Say so on the real stderr when the UI thread ignores a request.

        The alternative, waiting forever, would leave a process nobody can
        interrupt: the terminal is in raw mode and the thread that reads keys
        is the one that is stuck.
        """
        stream = self._original_streams.get("stderr") or sys.__stderr__
        try:
            stream.write(
                f"\nwarning: the REPL front end {what} within "
                f"{int(_PARK_TIMEOUT)}s; continuing without it\n"
            )
            stream.flush()
        except Exception:
            pass

    def _install_proxies(self) -> None:
        if self._original_streams:
            return
        stderr = sys.stderr
        self._original_streams = {"stderr": stderr}
        self._router.set_target("stderr", stderr)
        sys.stderr = _StreamProxy(self._router, "stderr", stderr)
        stdout = sys.stdout
        if _is_tty(stdout):
            self._original_streams["stdout"] = stdout
            self._router.set_target("stdout", stdout)
            sys.stdout = _StreamProxy(self._router, "stdout", stdout)

    def _uninstall_proxies(self) -> None:
        if not self._original_streams:
            return
        self._router.flush_partial()
        sys.stderr = self._original_streams["stderr"]
        if "stdout" in self._original_streams:
            sys.stdout = self._original_streams["stdout"]
        self._original_streams = {}

    def next_event(self, timeout: float | None = None) -> ReplEvent | None:
        """Block for the next event; ``None`` when ``timeout`` elapses first."""
        with self._inbox_cv:
            if not self._inbox and not self._next:
                self._inbox_cv.wait(timeout=timeout)
            if self._next:
                event = ReplEvent(
                    "line", "\n\n".join(self._next), queued=True, handoff=True
                )
                self._next.clear()
            elif self._inbox:
                event = self._inbox.popleft()
            else:
                return None
        # Echo a queued line right above its own turn's output.
        if event.queued and fmt._console.is_terminal:
            fmt.repl_prompt_echo(event.text)
        return event

    @contextlib.contextmanager
    def turn(self):
        """Run one turn on the main thread.

        Marks the UI busy for its duration and turns a Ctrl-C that landed
        outside the agent loop's own handlers (a state command, cleanup)
        into a warning plus a recall of the queued lines.
        """
        started = False
        try:
            # Inside the try, so a Ctrl-C landing here can't leave the flags set.
            with self._inbox_cv:
                self._turn_active = True
            self.set_busy(True)
            started = True
            yield
        except KeyboardInterrupt:
            if not started:
                raise
            fmt.warning("interrupted.")
            self.recall_queued()
        finally:
            with self._inbox_cv:
                self._turn_active = False
            self.set_busy(False)

    def steer(self, text: str) -> bool:
        """Run *text* right after the current step, ahead of queued lines.

        Returns False for anything but plain text typed during a turn, which then goes through Enter.
        """
        if not parse_input_line(text).is_plain_text:
            return False
        with self._inbox_cv:
            if not self._turn_active:
                return False
            self._next.append(text)
            self._inbox_cv.notify()
        self.flash("runs after the current step")
        return True

    def steering_pending(self) -> bool:
        with self._inbox_cv:
            return bool(self._next)

    def recall_queued(self) -> None:
        """Move lines queued during an interrupted turn back into the editor.

        A follow-up typed while the model was on the wrong track should not
        run unattended after the interrupt. An exit command stays queued:
        that one the user wants honored regardless.
        """
        with self._inbox_cv:
            texts = list(self._next)
            self._next.clear()
            recalled = [
                e for e in self._inbox if e.queued and not _is_exit_command(e.text)
            ]
            for event in recalled:
                self._inbox.remove(event)
        texts += [e.text for e in recalled]
        if not texts:
            return
        self.prepend_to_editor("\n\n".join(texts))
        self.flash("queued messages moved back to the editor")

    def prepend_to_editor(self, text: str) -> None:
        with self._lock:
            self._recalled = _stack(text, self._recalled)
        self._router.call_in_prompt(self._claim_recalled)

    def _claim_recalled(self) -> None:
        # A prompt that already accepted its line is on its way out, so the next one takes the text instead.
        app = self._app()
        if app is None or app.is_done:
            return
        with self._lock:
            text, self._recalled = self._recalled, None
        if not text:
            return
        try:
            buffer = self._buffer()
            buffer.text = _stack(text, buffer.text)
            buffer.cursor_position = len(buffer.text)
        except Exception:
            pass

    def set_busy(self, busy: bool) -> None:
        with self._lock:
            if busy == self._busy:
                return
            self._busy = busy
            self._busy_since = time.monotonic()
        self._wake.set()
        self.refresh()

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def queued(self) -> list[str]:
        with self._inbox_cv:
            return [e.text for e in self._inbox if e.queued]

    def flash(self, text: str, seconds: float = _FLASH_SECONDS) -> None:
        with self._lock:
            self._flash = (text, time.monotonic() + seconds)
        self._wake.set()
        self.refresh()

    def flash_text(self) -> str | None:
        with self._lock:
            if self._flash is None:
                return None
            text, until = self._flash
            if time.monotonic() >= until:
                self._flash = None
                return None
            return text

    @contextlib.contextmanager
    def _slot(self, slot: _Slot, handle=None):
        with self._lock:
            self._slots.append(slot)
        self._wake.set()
        self.refresh()

        def dismiss() -> None:
            with self._lock:
                if slot in self._slots:
                    self._slots.remove(slot)
            self.refresh()

        try:
            yield dismiss if handle is None else handle
        finally:
            dismiss()

    def llm_spinner(self, label: str):
        return self._slot(_SpinnerSlot(label))

    def command_spinner(self, label: str, timeout: float | None):
        return self._slot(_CommandSlot(label, timeout))

    def step_spinner(self, label: str):
        slot = _StepSlot(label)
        return self._slot(slot, slot.update)

    def input_marquee(self, text: str):
        return self._slot(_MarqueeSlot(text))

    def input_marquee_then_spinner(self, text: str, spinner_label: str, delay: float):
        return self._slot(_SpinnerSlot(spinner_label, preview=text, delay=delay))

    def stream_raw(self):
        slot = _StreamSlot()
        return self._slot(slot, lambda text: slot.update(answer=text))

    def stream_channels(self):
        slot = _StreamSlot()
        return self._slot(slot, slot.update)

    def suspend(self):
        return self.suspended()

    def slots(self) -> list[_Slot]:
        with self._lock:
            return list(self._slots)

    def refresh(self) -> None:
        app = self._router.app
        if app is None:
            return
        try:
            app.invalidate()
        except Exception:
            pass

    def _animating(self) -> bool:
        with self._lock:
            if self._slots or self._flash is not None:
                return True
            return self._busy and fmt.animations_enabled()

    def _tick(self) -> None:
        while not self._stopping:
            if self._animating():
                self.refresh()
                time.sleep(_TICK_SECONDS)
            else:
                self._wake.wait(timeout=1.0)
                self._wake.clear()

    @contextlib.contextmanager
    def suspended(self):
        """Give the raw terminal to the main thread for a nested prompt."""
        with self._park_cv:
            self._suspend_count += 1
            first = self._suspend_count == 1
        if first:
            self._park_ui_thread("did not release the terminal")
        try:
            yield
        finally:
            with self._park_cv:
                self._suspend_count -= 1
                if self._suspend_count == 0:
                    self._install_proxies()
                    self._park_cv.notify_all()

    def _exit_prompt(self) -> None:
        app = self._router.app
        if app is None:
            return

        def _exit() -> None:
            try:
                if not app.is_done:
                    app.exit(result=_Leave)
            except Exception:
                pass

        self._router.call_in_prompt(_exit)

    def interrupt_turn(self) -> None:
        """Ctrl-C while a turn is running."""
        now = time.monotonic()
        if now - self._last_interrupt < _INTERRUPT_DEBOUNCE:
            return
        self._last_interrupt = now
        self.flash("interrupting…")
        _interrupt_main_thread()

    def _handle_idle_interrupt(self) -> bool:
        """Ctrl-C at an idle prompt. Returns True when the session should end."""
        text = getattr(self._buffer(), "text", "") or ""
        if text:
            self._ctrl_c_armed = False
            return False
        if not self._ctrl_c_armed and self._has_conversation():
            self._ctrl_c_armed = True
            fmt.info("Press Ctrl-C again or Ctrl-D to exit")
            return False
        return True

    def _run(self) -> None:
        try:
            while self._wait_unparked():
                default = self._saved_document
                self._saved_document = None
                with self._lock:
                    recalled, self._recalled = self._recalled, None
                if recalled:
                    default = _stack(recalled, getattr(default, "text", default))
                try:
                    result = self._session.prompt(
                        self.prompt_message,
                        default=default if default is not None else "",
                        pre_run=self._on_pre_run,
                    )
                except KeyboardInterrupt:
                    self._router.prompt_finished()
                    if self._handle_idle_interrupt():
                        break
                    continue
                except EOFError:
                    self._router.prompt_finished()
                    if self._busy:
                        self.flash("a turn is running: Ctrl-C interrupts it")
                        continue
                    break
                except BaseException as exc:
                    self._router.prompt_finished()
                    if not isinstance(exc, StopIteration):
                        fmt.error(f"prompt failed: {type(exc).__name__}: {exc}")
                    break
                self._router.prompt_finished()
                if result is _Leave:
                    self._save_document()
                    continue
                self._ctrl_c_armed = False
                text = result if isinstance(result, str) else ""
                self._submit(text)
                if _is_exit_command(text):
                    # The main loop exits once the current turn is over.
                    break
        finally:
            self._parked.set()
            with self._inbox_cv:
                self._inbox.append(ReplEvent("exit"))
                self._inbox_cv.notify()

    def _wait_unparked(self) -> bool:
        with self._park_cv:
            while self._suspend_count > 0 and not self._stopping:
                self._parked.set()
                self._park_cv.wait()
            self._parked.clear()
            return not self._stopping

    def _on_pre_run(self) -> None:
        app = self._session.app
        self._router.prompt_started(app, app.loop, contextvars.copy_context())
        # A stop or suspend requested between two prompts had no app to exit.
        if self._stopping or self._suspend_count > 0:
            app.exit(result=_Leave)

    def _save_document(self) -> None:
        document = getattr(self._buffer(), "document", None)
        if document is not None and document.text:
            self._saved_document = document

    def _submit(self, text: str) -> None:
        if not text.strip():
            return
        event = ReplEvent("line", text, queued=self._busy)
        if not event.queued and fmt._console.is_terminal:
            fmt.repl_prompt_echo(text)
        with self._inbox_cv:
            self._inbox.append(event)
            self._inbox_cv.notify()
        if event.queued:
            self.flash("queued, runs after the current turn")
        self.refresh()

    def _fallback_slot(self, rows: int, input_rows: int) -> _Slot | None:
        """A plain busy spinner for the gaps in a turn where nothing else is shown."""
        with self._lock:
            if not self._busy or self._slots:
                return None
            since = self._busy_since
        if (
            time.monotonic() - since < _FALLBACK_BUSY_DELAY
            or not fmt.animations_enabled()
            or rows <= input_rows
        ):
            return None
        slot = _SpinnerSlot("Thinking")
        slot.started = since
        return slot

    def live_visible(self) -> bool:
        with self._lock:
            if any(slot.has_content() for slot in self._slots):
                return True
        _, rows = self._terminal_size() or (80, 24)
        if self._fallback_slot(rows, self._input_rows()) is not None:
            return True
        return bool(self.queued) or self.steering_pending()

    def live_lines(
        self,
        width: int,
        rows: int,
        input_rows: int,
        *,
        status_rows: int | None = None,
    ) -> list[list[tuple[str, str]]]:
        """Lines for the status region: active slots, then lines typed with Alt+Enter, then queued lines.

        With *status_rows*, the result fits in that many rows.
        Slots come first and show the end of their output, then as many pending lines as still fit, oldest first.
        """
        if status_rows is not None and status_rows <= 0:
            return []
        slots = self.slots()
        shown = [slot for slot in slots if slot.has_content()]
        if not slots and (fallback := self._fallback_slot(rows, input_rows)):
            shown = [fallback]
        pending = self._pending_lines()
        if status_rows is None:
            shown_pending = pending
            remaining = None
            budget = _slot_budget(rows, input_rows, len(pending))
        else:
            # Slots keep at least one row, unless that is the only row there is.
            cap = max(status_rows - 1, 1) if shown else status_rows
            shown_pending = pending[:cap]
            remaining = status_rows - len(shown_pending)
            budget = _slot_budget(rows, input_rows, len(pending), remaining)

        lines: list[list[tuple[str, str]]] = []
        for slot in shown:
            if remaining is not None and remaining <= 0:
                break
            slot_budget = budget if remaining is None else min(budget, remaining)
            try:
                slot_lines = slot.render_lines(width, slot_budget)
            except Exception:
                continue
            if remaining is not None:
                slot_lines = slot_lines[-remaining:]
                remaining -= len(slot_lines)
            lines.extend(slot_lines)
        if status_rows is not None and not lines:
            shown_pending = pending[:status_rows]
        for kind, index, line in shown_pending:
            label = kind.ljust(6) if index == 0 else "      "
            lines.append(
                [
                    (f"class:{kind}.label", f"  {label} "),
                    (f"class:{kind}.text", _preview(line, width - 12)),
                ]
            )
        return lines

    def placeholder(self) -> str:
        return _BUSY_PLACEHOLDER if self._busy else _IDLE_PLACEHOLDER

    def prompt_style(self) -> str:
        return "class:prompt.busy" if self._busy else "class:prompt"

    def _busy_phase(self, period: float) -> float | None:
        """How far into a *period*-second cycle the busy animations are, or ``None`` when they shouldn't play."""
        if not self._busy or not fmt.animations_enabled():
            return None
        t = (time.monotonic() - self._busy_since) / period
        return t - int(t)

    def border_phase(self) -> float | None:
        return self._busy_phase(_BORDER_CYCLE_SECONDS)


class _StatusControl(UIControl):
    """The status region above the input, trimmed to the height the layout gives it."""

    def __init__(self, ui: ReplUI) -> None:
        self._ui = ui

    def is_focusable(self) -> bool:
        return False

    def preferred_height(
        self,
        width: int,
        max_available_height: int,
        wrap_lines: bool,
        get_line_prefix,
    ) -> int:
        return self._ui.live_line_count(max(width, 1))

    def create_content(self, width: int, height: int) -> UIContent:
        _, rows = self._ui._terminal_size() or (80, 24)
        lines = self._ui.live_lines(
            max(width, 1), rows, self._ui._input_rows(), status_rows=height
        )
        return UIContent(
            get_line=lambda i: lines[i] if 0 <= i < len(lines) else [],
            line_count=len(lines),
            show_cursor=False,
        )


class _BorderControl(UIControl):
    """One side of the input frame, colored cell by cell while a turn runs."""

    def __init__(self, ui: ReplUI, side: str) -> None:
        self._ui = ui
        self._side = side

    def is_focusable(self) -> bool:
        return False

    def create_content(self, width: int, height: int) -> UIContent:
        # Each side records its length so the others can place their cells around the box.
        if self._side in ("top", "bottom"):
            self._ui._frame_width = max(width, 2)
            line = self._ui._border_row_fragments(self._side, width)
            return UIContent(get_line=lambda _i: line, line_count=1, show_cursor=False)
        h = max(height, 1)
        self._ui._frame_inner_height = h
        rows = self._ui._border_col_fragments(self._side, h)
        return UIContent(
            get_line=lambda i: rows[i] if 0 <= i < len(rows) else rows[-1],
            line_count=h,
            show_cursor=False,
        )


def _with_right_hint(fragments: list, hint: str, width: int | None) -> list:
    """Append ``hint`` right-aligned when the toolbar has room for it."""
    if width is None:
        return fragments
    gap = width - fragment_list_width(fragments) - len(hint) - 2
    if gap < 4:
        return fragments
    return fragments + [("", " " * gap), ("class:bottom-toolbar.tip", hint)]


class _ShrinkWrap(Container):
    """Give a container exactly its preferred height.

    The renderer hands the root layout every row below the cursor, and the
    framed input would grow to fill them. Capping the height at the preferred
    value keeps the box tight around the text while completion menus still
    get the space they reserve.

    With *ui*, an empty input also gives up its wrapped placeholder rows to the status region above it.
    Typed text keeps its rows.
    """

    def __init__(self, content, *, ui: ReplUI | None = None) -> None:
        self.content = content
        self._ui = ui

    def reset(self) -> None:
        self.content.reset()

    def preferred_width(self, max_available_width: int):
        return self.content.preferred_width(max_available_width)

    def preferred_height(self, width: int, max_available_height: int):
        d = self.content.preferred_height(width, max_available_height)
        preferred = max(d.preferred, d.min)
        empty = self._ui is not None and not self._ui._has_input_text()
        keep = min(preferred, d.min + 1) if empty else preferred
        floor = max(d.min, min(keep, max_available_height))
        if empty and self._ui.live_visible():
            wanted = self._ui.live_line_count(max(width, 1))
            preferred = min(preferred, max(floor, max_available_height - wanted))
        return Dimension(min=floor, max=preferred, preferred=preferred)

    def write_to_screen(self, *args, **kwargs) -> None:
        self.content.write_to_screen(*args, **kwargs)

    def is_modal(self) -> bool:
        return self.content.is_modal()

    def get_key_bindings(self):
        return self.content.get_key_bindings()

    def get_children(self):
        return [self.content]


def _render_ansi(renderable, width: int) -> str:
    """Render a Rich renderable to an ANSI string at the given width."""
    real = fmt._console
    console = fmt.TerminalConsole(
        file=io.StringIO(),
        force_terminal=True,
        color_system=real.color_system,
        no_color=real.no_color,
        width=max(width, 1),
        legacy_windows=False,
        highlight=False,
        markup=False,
        emoji=False,
    )
    console.print(renderable, end="")
    return console.file.getvalue().rstrip("\n")


def copy_to_clipboard(text: str | None) -> None:
    """Copy text to the system clipboard (best-effort, platform-dependent)."""
    if not text:
        fmt.warning("nothing to copy: no output yet.")
        return
    import shutil
    import subprocess

    if sys.platform == "darwin":
        cmd = ["pbcopy"]
    elif sys.platform == "win32":
        cmd = ["clip"]
    else:
        if shutil.which("wl-copy"):
            cmd = ["wl-copy"]
        elif shutil.which("xclip"):
            cmd = ["xclip", "-selection", "clipboard"]
        else:
            fmt.warning("no clipboard utility found (install xclip or wl-clipboard).")
            return
    try:
        subprocess.run(cmd, input=text.encode(), check=True, timeout=5)
        fmt.info("copied to clipboard.")
    except (subprocess.SubprocessError, FileNotFoundError) as exc:
        fmt.warning(f"clipboard copy failed: {exc}")
