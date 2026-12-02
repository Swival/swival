"""ANSI-formatted stderr output using Rich."""

import contextlib
import difflib
import functools
import inspect
import math
import os
import sys
import threading
import time

from rich.cells import cell_len
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.rule import Rule
from rich.spinner import Spinner
from rich.segment import Segment, Segments
from rich.style import Style
from rich.text import Text

from .cost import CostSnapshot
from .terminal import terminal_safe_text


class TerminalConsole(Console):
    """Keep external text inert while retaining Rich's own terminal controls."""

    def render(self, renderable, options=None):
        if isinstance(renderable, str):
            renderable = terminal_safe_text(renderable)
        elif isinstance(renderable, Text):
            safe = terminal_safe_text(renderable.plain)
            if safe != renderable.plain:
                renderable = renderable.copy()
                renderable.plain = safe
        for segment in super().render(renderable, options):
            if segment.control:
                yield segment
                continue
            text, style, _ = segment
            if style and style.link:
                link = style.link
                if terminal_safe_text(link) != link or "\n" in link or "\t" in link:
                    style = style.update_link(None)
            yield Segment(terminal_safe_text(text), style)


_console = TerminalConsole(stderr=True)
_stdout_console = TerminalConsole(stderr=False)

_think_count = 0

_active_live_suspend = None

# Installed by the interactive REPL, which draws transient displays inside
# its own prompt layout. While it is set, the Live-based paths below hand
# over to it; without it (one-shot mode, Session, tests) nothing changes.
_live_backend = None


def _noop(*_args, **_kwargs) -> None:
    return


def set_live_backend(backend) -> None:
    global _live_backend
    _live_backend = backend


def has_live_backend() -> bool:
    return _live_backend is not None


def _live_display(fn):
    """Route a transient display to the right renderer.

    Off a terminal it is a no-op yielding a dummy handle. With a live backend
    installed, the backend method of the same name and arguments takes over.
    Otherwise the decorated generator runs the Rich implementation. Keeping
    the policy here means a new display cannot forget the backend and draw a
    Live region under the REPL prompt.
    """
    rich_display = contextlib.contextmanager(fn)
    signature = inspect.signature(fn)

    @contextlib.contextmanager
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not _console.is_terminal:
            yield _noop
            return
        backend = _live_backend
        if backend is not None:
            # Bind defaults so backend methods need not repeat them.
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            with getattr(backend, fn.__name__)(*bound.args, **bound.kwargs) as handle:
                yield handle
            return
        with rich_display(*args, **kwargs) as handle:
            yield handle

    return wrapper


@contextlib.contextmanager
def suspend_live():
    """Hand the raw terminal to an interactive prompt for the duration.

    Stops the active live display, if any, and parks the REPL front end when
    one owns the terminal, so ``input()`` and nested prompt_toolkit
    applications render on a clean screen. Everything resumes when the block
    exits.
    """
    with contextlib.ExitStack() as stack:
        if _active_live_suspend is not None:
            stack.callback(_active_live_suspend())
        if _live_backend is not None:
            stack.enter_context(_live_backend.suspend())
        yield


def format_duration(seconds: float) -> str:
    """Compact elapsed time: ``3.2s``, ``4m05s``, ``1h12m``."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:0.1f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


def reset_state() -> None:
    """Reset all module-level rendering state (think tree counter, etc.)."""
    global _think_count
    _think_count = 0


def init(*, color: bool = False, no_color: bool = False) -> None:
    """Reconfigure the module-level console from CLI flags.

    Call once at startup, before any output.
    """
    global _console, _stdout_console
    kwargs: dict = {"stderr": True}
    stdout_kwargs: dict = {"stderr": False}
    if color:
        kwargs["force_terminal"] = True
        kwargs["no_color"] = False
    if no_color:
        kwargs["no_color"] = True
        stdout_kwargs["no_color"] = True
    _console = TerminalConsole(**kwargs)
    _stdout_console = TerminalConsole(**stdout_kwargs)


# -- Turn structure ----------------------------------------------------------


_TURN_GRADIENT = [
    (0, 180, 220),  # cyan
    (60, 120, 220),  # blue
    (160, 80, 200),  # magenta
]


def _gradient_line(
    stops: list[tuple[int, int, int]], phase: float = 0.0, title: str | None = None
) -> Text:
    """A horizontal gradient rule, optionally with a centered bold title.

    *phase* shifts the gradient sideways (wrapping at 1.0), so animating it
    across a few cycles makes the colors flow into place before they settle.
    """
    width = _console.width or 80
    text = Text()

    def _dash(i: int) -> None:
        t = ((i / max(width - 1, 1)) + phase) % 1.0
        r, g, b = _lerp_color(stops, t)
        text.append("─", style=Style(color=f"rgb({r},{g},{b})"))

    if title is None:
        for i in range(width):
            _dash(i)
        return text
    title_str = f" {title} "
    side = max((width - len(title_str)) // 2, 0)
    for i in range(side):
        _dash(i)
    text.append(title_str, style=Style(bold=True, color="white"))
    for i in range(side + len(title_str), width):
        _dash(i)
    return text


class _GradientRule:
    """A horizontal rule with a gradient color ramp and centered title."""

    def __init__(self, title: str):
        self.title = title

    def __rich_console__(self, console, options):
        yield from _gradient_line(_TURN_GRADIENT, title=self.title).__rich_console__(
            console, options
        )


def _turn_title(n: int, max_n: int, token_est: int, context_length: int | None) -> str:
    if context_length:
        pct = token_est * 100 // context_length
        return f"Turn {n}/{max_n} (~{token_est:,} / {context_length:,} tokens, {pct}%)"
    return f"Turn {n}/{max_n} (~{token_est:,} tokens)"


def _turn_rule_text(title: str, phase: float = 0.0) -> Text:
    """The turn rule whose gradient can be shifted sideways by *phase*.

    At ``phase == 0`` it matches the static :class:`_GradientRule`; animating
    the phase down to zero makes the colors flow into place before they settle.
    """
    return _gradient_line(_TURN_GRADIENT, phase, title)


def _animate_turn_rule(title: str) -> None:
    """Flow the gradient across the turn rule a couple of cycles, then freeze."""
    frames, cycles = 12, 1.5
    with Live(console=_console, transient=False, auto_refresh=False) as live:
        for f in range(frames):
            phase = (1.0 - f / (frames - 1)) * cycles
            live.update(_turn_rule_text(title, phase), refresh=True)
            time.sleep(0.016)
        live.update(_turn_rule_text(title, 0.0), refresh=True)


def turn_header(
    n: int, max_n: int, token_est: int, context_length: int | None = None
) -> None:
    reset_state()
    _console.print()
    title = _turn_title(n, max_n, token_est, context_length)
    if not _console.is_terminal:
        _console.print(Rule(title, style="cyan"))
    elif n <= 1 and animations_enabled() and _live_backend is None:
        # Animate only the opening turn of each request; the agent's own
        # follow-up turns settle to a static rule so a long internal loop
        # doesn't pay the animation cost on every iteration. The REPL front
        # end skips it too: a Live region cannot share the screen with the
        # prompt drawn below it.
        _animate_turn_rule(title)
    else:
        _console.print(_GradientRule(title))


def llm_timing(elapsed: float, finish_reason: str) -> None:
    style = "green" if finish_reason == "stop" else "yellow"
    text = Text()
    text.append(f"  LLM responded in {elapsed:.1f}s", style=style)
    text.append(f"  finish_reason={escape(str(finish_reason))}", style=style)
    _console.print(text)


def _format_usd(value: float) -> str:
    if value < 0.01:
        return f"${value:.6f}"
    if value < 1.00:
        return f"${value:.4f}"
    return f"${value:.2f}"


def session_cost_line(snapshot: CostSnapshot) -> str | None:
    """Render the cumulative session cost line, or None when it is unknown.

    A subtotal that would render as zero is indistinguishable from missing
    pricing, so it yields nothing rather than a misleading ``~$0.000000``.
    """
    if snapshot.priced_calls == 0:
        return None
    formatted = _format_usd(snapshot.known_usd)
    if formatted == "$0.000000":
        return None
    amount = f"~{formatted}"
    if snapshot.unpriced_calls > 0:
        n = snapshot.unpriced_calls
        plural = "s" if n != 1 else ""
        return f"  Known session cost: {amount} ({n} call{plural} unpriced)"
    return f"  Session cost: {amount}"


def session_cost_render(line: str) -> None:
    """Print an already-formatted session cost line, so a caller that
    fingerprints the line prints exactly the string it compared."""
    _console.print(Text(line, style="dim"))


def session_cost(snapshot: CostSnapshot) -> None:
    line = session_cost_line(snapshot)
    if line is not None:
        session_cost_render(line)


_SPINNER_PHASES: list[tuple[float, str, str, str]] = [
    # (min_seconds, spinner_name, style, verb)
    (0, "dots", "cyan", "Thinking"),
    (3, "dots2", "cyan", "Reasoning"),
    (8, "dots3", "blue", "Composing"),
    (15, "dots", "magenta", "Elaborating"),
    (25, "dots2", "blue", "Refining"),
    (40, "dots3", "cyan", "Polishing"),
]


def spinner_phase(elapsed: float) -> tuple[int, str, str, str]:
    """The ``(index, spinner_name, style, verb)`` in effect after ``elapsed``."""
    index = 0
    for i, phase in enumerate(_SPINNER_PHASES):
        if elapsed >= phase[0]:
            index = i
    _, name, style, verb = _SPINNER_PHASES[index]
    return index, name, style, verb


def split_spinner_label(label: str) -> tuple[str, str]:
    """Split ``"Thinking (turn 2/5)"`` into the first description and the
    parenthesized suffix the later phase verbs keep."""
    if "(" in label:
        suffix = " " + label[label.index("(") :].strip()
        return f"{_SPINNER_PHASES[0][3]}{suffix}", suffix
    return label, ""


def command_label(label: str | None) -> str:
    """One-line, length-capped label for a running command."""
    label = " ".join((label or "command").split())
    if len(label) > 50:
        label = label[:49] + "…"
    return label


@_live_display
def llm_spinner(label: str = "Thinking"):
    """Context manager showing a phase-cycling spinner on stderr.

    The spinner style and label evolve over time to give the perception
    of progress through distinct work stages. Yields a ``dismiss()``
    callable that early-stops the display so a different live region
    can take over.
    """
    initial_desc, suffix = split_spinner_label(label)

    spinner_col = SpinnerColumn("dots", style="cyan", speed=1.5)
    progress = Progress(
        spinner_col,
        TextColumn("  {task.description}"),
        TimeElapsedColumn(),
        console=_console,
        transient=True,
        refresh_per_second=16,
    )

    stop = threading.Event()
    dismissed = threading.Event()

    def _cycle_phases(task_id):
        t0 = time.monotonic()
        phase_idx = 0
        while not stop.wait(0.3):
            new_idx, name, style, verb = spinner_phase(time.monotonic() - t0)
            if new_idx != phase_idx:
                phase_idx = new_idx
                spinner_col.spinner = Spinner(name, style=style, speed=1.5)
                progress.update(task_id, description=f"{verb}{suffix}")

    progress.start()
    tid = progress.add_task(initial_desc, total=None)
    t = threading.Thread(target=_cycle_phases, args=(tid,), daemon=True)
    t.start()

    def dismiss() -> None:
        if dismissed.is_set():
            return
        dismissed.set()
        stop.set()
        t.join(timeout=1)
        progress.stop()

    try:
        yield dismiss
    finally:
        dismiss()


@_live_display
def command_spinner(label: str, timeout: float | None = None):
    """Progress display on stderr while a shell command runs.

    With a positive *timeout*, shows a bar filling toward the timeout deadline
    plus an elapsed timer; without one, falls back to an indeterminate spinner.
    Transient: the line is wiped on exit so the command's captured output prints
    cleanly afterwards. No-op when stderr is not a terminal. Yields a
    ``dismiss()`` callable that early-stops the display.

    Only one Rich live display may be active at a time, so callers must not
    start this while another live display (e.g. the LLM spinner) is running.
    """
    label = command_label(label)

    determinate = bool(timeout and timeout > 0)
    columns = [
        SpinnerColumn("dots", style="cyan", speed=1.5),
        TextColumn("  Running {task.description}"),
    ]
    if determinate:
        columns += [
            BarColumn(bar_width=30),
            TaskProgressColumn(),
            TextColumn("[dim]of timeout[/dim]"),
        ]
    columns.append(TimeElapsedColumn())

    progress = Progress(
        *columns,
        console=_console,
        transient=True,
        refresh_per_second=12,
    )

    stop = threading.Event()
    dismissed = threading.Event()
    progress.start()
    task_id = progress.add_task(escape(label), total=timeout if determinate else None)

    advancer: threading.Thread | None = None
    if determinate:
        (task,) = progress.tasks

        def _advance():
            while not stop.wait(0.1):
                progress.update(task_id, completed=min(task.elapsed, timeout))

        advancer = threading.Thread(target=_advance, daemon=True)
        advancer.start()

    def _suspend():
        progress.stop()

        def _resume():
            if dismissed.is_set():
                return
            progress.reset(task_id, total=timeout if determinate else None)
            progress.start()

        return _resume

    global _active_live_suspend
    _active_live_suspend = _suspend

    def dismiss() -> None:
        global _active_live_suspend
        if dismissed.is_set():
            return
        dismissed.set()
        if _active_live_suspend is _suspend:
            _active_live_suspend = None
        stop.set()
        if advancer is not None:
            advancer.join(timeout=1)
        progress.stop()

    try:
        yield dismiss
    finally:
        dismiss()


@_live_display
def step_spinner(label: str):
    """Spinner with a live-updatable label plus an elapsed timer on stderr.

    Yields an ``update(text)`` callable that replaces the displayed label,
    safe to call from worker threads. Transient: the line is wiped on exit.
    No-op when stderr is not a terminal.

    Only one Rich live display may be active at a time, so callers must not
    start this while another live display is running.
    """
    progress = Progress(
        SpinnerColumn("dots", style="cyan", speed=1.5),
        TextColumn("  {task.description}"),
        TimeElapsedColumn(),
        console=_console,
        transient=True,
        refresh_per_second=12,
    )
    progress.start()
    task_id = progress.add_task(escape(label), total=None)
    stopped = threading.Event()

    def update(text: str) -> None:
        if stopped.is_set():
            return
        try:
            progress.update(task_id, description=escape(text))
        except Exception:
            pass

    def _suspend():
        progress.stop()

        def _resume():
            if stopped.is_set():
                return
            progress.start()

        return _resume

    global _active_live_suspend
    _active_live_suspend = _suspend

    try:
        yield update
    finally:
        stopped.set()
        if _active_live_suspend is _suspend:
            _active_live_suspend = None
        progress.stop()


_INPUT_MARQUEE_PREFIX = "  > "
_INPUT_MARQUEE_SEPARATOR = "   ·   "
MARQUEE_FRAME_SECONDS = 0.06


def _clip_cells(text: str, cells: int) -> str:
    """The longest start of *text* that fits in *cells* terminal cells."""
    used = 0
    for i, ch in enumerate(text):
        used += cell_len(ch)
        if used > cells:
            return text[:i]
    return text


def _marquee_window(text: str, offset: int, cells: int) -> str:
    """What a marquee scrolling *text* by *offset* characters shows in *cells* cells."""
    base = text + _INPUT_MARQUEE_SEPARATOR
    start = offset % len(base)
    repeats = math.ceil((start + cells) / len(base)) + 1
    return _clip_cells((base * repeats)[start:], cells)


def _append_glow(
    line: Text,
    chars: str,
    *,
    spread: float,
    shift: float,
    band: float,
    radius: float,
    base: float = 0.0,
    gain: float = 0.85,
    bold_above: float = -1.0,
) -> None:
    """Append *chars* colored along the gradient, lit up toward white around index *band*."""
    span = max(len(chars) - 1, 1)
    for i, ch in enumerate(chars):
        glow = max(0.0, 1.0 - abs(i - band) / radius)
        glow *= glow
        style = glow_style(
            (i / span) * spread + shift, base + glow * gain, glow > bold_above
        )
        line.append(ch, style=style)


def _input_marquee_text(text: str, offset: int, width: int) -> Text:
    flat = " ".join(text.split()) or "Thinking"
    content_width = max(width - len(_INPUT_MARQUEE_PREFIX), 20)
    line = Text(_INPUT_MARQUEE_PREFIX, style="bold cyan")
    _append_glow(
        line,
        _marquee_window(flat, offset, content_width),
        spread=0.65,
        shift=offset * 0.02,
        band=(offset * 1.4) % (content_width + 24) - 12,
        radius=9.0,
        bold_above=0.35,
    )
    return line


@_live_display
def input_marquee(text: str):
    """Context manager showing a scrolling marquee of ``text`` on stderr.

    Used by the REPL as visual feedback while the LLM is processing the
    user's prompt. The line is cleared as soon as the context exits.
    """

    def _frame(offset: int) -> Text:
        return _input_marquee_text(text, offset, _console.width)

    stop = threading.Event()
    dismissed = threading.Event()
    live = Live(
        _frame(0),
        console=_console,
        auto_refresh=False,
        transient=True,
    )

    def _scroll():
        offset = 0
        while not stop.wait(MARQUEE_FRAME_SECONDS):
            offset += 1
            try:
                live.update(_frame(offset), refresh=True)
            except Exception:
                break

    live.start()
    t = threading.Thread(target=_scroll, daemon=True)
    t.start()

    def dismiss() -> None:
        if dismissed.is_set():
            return
        dismissed.set()
        stop.set()
        t.join(timeout=1)
        live.stop()

    try:
        yield dismiss
    finally:
        dismiss()


@_live_display
def input_marquee_then_spinner(text: str, spinner_label: str, delay: float = 4.0):
    """Show the input marquee, then swap to the labeled spinner after ``delay``.

    Gives instant feedback (the scrolling tail of what was sent to the model)
    while keeping the turn-state spinner available for slower prefills. The
    yielded ``dismiss()`` stops whichever indicator is currently active and
    cancels any pending transition.
    """
    marquee_cm = input_marquee(text)
    marquee_dismiss = marquee_cm.__enter__()

    lock = threading.Lock()
    state = {"phase": "marquee", "dismissed": False}
    spinner_cm: dict = {"cm": None, "dismiss": None}
    stop_timer = threading.Event()

    def _transition():
        if stop_timer.wait(delay):
            return
        try:
            with lock:
                if state["dismissed"] or state["phase"] != "marquee":
                    return
                state["phase"] = "transitioning"

            marquee_dismiss()
            cm = llm_spinner(spinner_label)
            d = cm.__enter__()

            with lock:
                spinner_cm["cm"] = cm
                spinner_cm["dismiss"] = d
                if state["dismissed"]:
                    state["phase"] = "spinner"
                    needs_dismiss = True
                else:
                    state["phase"] = "spinner"
                    needs_dismiss = False
            if needs_dismiss:
                d()
        except Exception as exc:
            with lock:
                state["phase"] = "failed"
            warning(f"prefill spinner transition failed: {exc!r}")

    t = threading.Thread(target=_transition, daemon=True)
    t.start()

    def dismiss() -> None:
        with lock:
            if state["dismissed"]:
                return
            state["dismissed"] = True
            stop_timer.set()
            phase = state["phase"]
            sd = spinner_cm["dismiss"]
        if phase == "marquee":
            marquee_dismiss()
        elif phase == "spinner" and sd is not None:
            sd()
        # phase == "transitioning": the transition thread will observe
        # state["dismissed"] after entering the spinner and dismiss it.
        # phase == "failed": both CMs are already torn down.

    try:
        yield dismiss
    finally:
        dismiss()
        t.join(timeout=0.5)
        marquee_cm.__exit__(None, None, None)
        if spinner_cm["cm"] is not None:
            spinner_cm["cm"].__exit__(None, None, None)


def _wrap_to_rows(line: str, width: int) -> list[str]:
    """Split a single source line into the visual rows it occupies at *width*,
    measured in display cells. An empty line is one (empty) row."""
    from rich.cells import cell_len

    if not line:
        return [""]
    if width >= 1 and line.isascii() and line.isprintable():
        return [line[i : i + width] for i in range(0, len(line), width)]
    rows: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for ch in line:
        w = cell_len(ch)
        if cur and cur_w + w > width:
            rows.append("".join(cur))
            cur, cur_w = [ch], w
        else:
            cur.append(ch)
            cur_w += w
    rows.append("".join(cur))
    return rows


def _collapse_blank_rows(rows: list[str]) -> list[str]:
    """Collapse runs of blank rows to a single blank and drop trailing blanks.

    Models routinely emit long runs of empty lines. Left alone they fill the
    streaming viewport with nothing, pushing real content off the top and
    sometimes leaving the region visually empty. A row counts as blank when it
    has no non-whitespace content, which also catches whitespace-only wrapped
    rows. Paragraph separation is preserved by keeping one blank per run.
    """
    out: list[str] = []
    prev_blank = False
    for row in rows:
        blank = not row.strip()
        if blank and prev_blank:
            continue
        out.append(row)
        prev_blank = blank
    while out and not out[-1].strip():
        out.pop()
    return out


def _wrap_to_content_rows(text: str, width: int) -> list[str]:
    """Wrap *text* into visual rows at *width* with blank runs collapsed."""
    width = max(width, 1)
    rows: list[str] = []
    for line in terminal_safe_text(text).split("\n"):
        rows.extend(_wrap_to_rows(line, width))
    return _collapse_blank_rows(rows)


def _wrap_and_tail(text: str, width: int, height: int) -> list[str]:
    """Return the last *height* visual rows of *text*, wrapped at *width*.

    Tails by visual rows rather than source lines, so a single paragraph that
    wraps to more than *height* rows is trimmed to its final rows instead of
    overflowing. This keeps the newest streamed output on screen; Rich's own
    overflow handling would crop from the top instead. Blank runs are collapsed
    before tailing so the visible window stays dense with real content.

    This is the wrapping/tailing half of the streaming display, kept free of
    styling so per-channel renderers can apply their own styles to the rows.
    """
    return _wrap_to_content_rows(text, width)[-max(height, 1) :]


def _tail_to_viewport(text: str, width: int, height: int) -> Text:
    """Dim-styled tail of *text* for the legacy single-channel stream view."""
    return Text("\n".join(_wrap_and_tail(text, width, height)), style="dim")


# When the answer has started streaming, the reasoning channel is demoted to a
# small tail above the answer so a long chain of thought can't crowd out the
# reply the user is actually waiting for.
_THINK_TAIL_ROWS = 3


def compose_stream_rows(
    reasoning: list[str], answer: list[str], activity: list[str], height: int
) -> Text:
    """Same layout as :func:`render_stream_channels`, for rows that are already wrapped."""
    height = max(height, 1)
    if not reasoning and not activity:
        return Text("\n".join(answer[-height:]), style="dim")

    if answer or reasoning:
        activity_max = 0 if height <= 1 else (1 if height <= 3 else 2)
    else:
        activity_max = min(2, height)
    activity_rows = activity[-activity_max:] if activity_max else []
    body = height - len(activity_rows)

    think_header = False
    think_rows: list[str] = []
    if reasoning and body > 0:
        if answer:
            if body >= 3:
                think_header = True
                think_rows = reasoning[-min(_THINK_TAIL_ROWS, body - 2) :]
        elif body >= 2:
            think_header = True
            think_rows = reasoning[-(body - 1) :]
        else:
            think_rows = reasoning[-1:]

    answer_budget = body - len(think_rows) - (1 if think_header else 0)
    answer_rows = answer[-answer_budget:] if answer_budget > 0 else []

    lines: list[tuple[str, str]] = []
    if think_header:
        lines.append(("thinking…", "dim italic"))
    lines += [(row, "dim italic") for row in think_rows]
    lines += [(row, "") for row in answer_rows]
    lines += [(row, "dim") for row in activity_rows]
    text = Text()
    for i, (row, style) in enumerate(lines):
        if i:
            text.append("\n")
        text.append(row, style=style)
    return text


def render_stream_channels(
    reasoning: str, answer: str, activity: str, width: int, height: int
) -> Text:
    """Compose the three streaming channels into a single viewport-sized Text.

    Layout, top to bottom: a dim/italic ``thinking…`` block, the normal-weight
    answer, then a dim activity tail for streamed tool-call metadata. Row budget
    is allocated by state so the answer keeps priority once it begins:

    - no reasoning and no activity: identical to the legacy single-stream view;
    - reasoning only (answer not started): reasoning fills the viewport;
    - answer present: the answer takes most rows, reasoning keeps a short tail.
    """
    # Blank channels stay hidden, even when all they hold is a stray control character.
    rows = [
        _wrap_to_content_rows(s, width) if s and s.strip() else []
        for s in (reasoning, answer, activity)
    ]
    return compose_stream_rows(*rows, height)


@_live_display
def stream_raw():
    """Context manager that displays streamed LLM output as plain text on stderr.

    Yields an ``update(text)`` callable that redraws the tail of the accumulated
    text as it arrives. The text is shown unformatted; the live region is
    transient, so it is wiped on exit and the caller can re-print the finished
    response with formatting.
    """
    with Live(
        console=_console,
        transient=True,
        auto_refresh=False,
        vertical_overflow="crop",
    ) as live:

        def update(text: str) -> None:
            height = max(_console.height - 2, 1)
            live.update(
                _tail_to_viewport(text, max(_console.width, 1), height),
                refresh=True,
            )

        yield update


@_live_display
def stream_channels():
    """Channel-aware variant of :func:`stream_raw`.

    Yields an ``update(reasoning, answer, activity)`` callable that redraws the
    viewport with thinking, answer, and tool-call activity styled distinctly.
    Like ``stream_raw`` the region is transient and a no-op off a terminal.
    """
    with Live(
        console=_console,
        transient=True,
        auto_refresh=False,
        vertical_overflow="crop",
    ) as live:

        def update(reasoning: str = "", answer: str = "", activity: str = "") -> None:
            height = max(_console.height - 2, 1)
            live.update(
                render_stream_channels(
                    reasoning, answer, activity, max(_console.width, 1), height
                ),
                refresh=True,
            )

        yield update


def thinking_block(text: str) -> None:
    """Print retained reasoning to stderr after a transient stream is wiped.

    Used by the opt-in ``--show-thinking`` retention so the thinking the user
    watched scroll by survives in scrollback. Dim/italic, stderr only — never
    the final-answer stdout channel.
    """
    if not text or not text.strip():
        return
    _console.print(Text("thinking", style="bold dim"))
    for line in text.splitlines():
        _console.print(Text(line, style="dim italic"))


def thinking_summary(lines: int, tokens: int) -> None:
    """Print a one-line collapsed note that reasoning was streamed and hidden."""
    _console.print(
        Text(f"  thinking: {lines} lines / ~{tokens} tokens, hidden", style="dim")
    )


def completion(turns: int, exit_code: str) -> None:
    if exit_code == "ok":
        _console.print(
            Text(f"  \u2713 Agent finished: {turns} turns", style="bold green")
        )
    else:
        _console.print(
            Text(f"  Agent finished: {turns} turns, exit={exit_code}", style="bold red")
        )


# -- Tool calls --------------------------------------------------------------


def tool_call(name: str, args_json: str) -> None:
    header = Text()
    header.append("  \u25b6 ", style="bold magenta")
    header.append(name, style="bold magenta")
    _console.print(header)
    if args_json:
        for line in args_json.splitlines():
            _console.print(Text(f"    {line}", style="dim"))


def tool_result(name: str, elapsed: float, preview: str) -> None:
    header = Text()
    header.append(f"  \u2713 {name}", style="green")
    header.append(f"  {elapsed:.1f}s", style="green")
    _console.print(header)
    if preview:
        _console.print(Text(f"    {preview}", style="dim"))


_DIFF_MAX_LINES = 50
_DIFF_MAX_BYTES = 4096

_FRAME_RESERVE = 8


def _sanitize_title(title, *, max_width: int) -> Text:
    """Return a single-line Text safe to use as a Panel title.

    Strips newlines, drops markup interpretation, and truncates to roughly
    ``max_width`` characters with an ellipsis if needed.
    """
    if isinstance(title, Text):
        plain = title.plain
        styled = title
    else:
        plain = str(title)
        styled = Text(plain)

    if "\n" in plain or "\r" in plain:
        plain = plain.replace("\r", " ").replace("\n", " ")
        styled = Text(plain)

    if max_width > 1 and len(plain) > max_width:
        styled = Text(plain[: max_width - 1] + "…")

    return styled


def _framed(
    body,
    *,
    title,
    subtitle=None,
    border_style: str = "dim",
) -> bool:
    """Print ``body`` inside a Rich Panel with sanitized title/subtitle.

    Returns True if a panel was printed, False when stderr is not a TTY
    (callers should then emit their own plain-text fallback).
    """
    if not _console.is_terminal:
        return False

    subtitle_obj = subtitle
    subtitle_width = 0
    if subtitle is not None:
        subtitle_obj = subtitle if isinstance(subtitle, Text) else Text(str(subtitle))
        subtitle_width = len(subtitle_obj.plain)

    available = max(_console.width - _FRAME_RESERVE - subtitle_width, 8)
    safe_title = _sanitize_title(title, max_width=available)

    panel = Panel(
        body,
        title=safe_title,
        title_align="left",
        subtitle=subtitle_obj,
        subtitle_align="right",
        border_style=border_style,
        padding=(0, 1),
    )
    _console.print(panel)
    return True


def tool_diff(file_path: str, old: str, new: str) -> None:
    """Print a colored unified diff of an edit to stderr."""
    diff_lines = list(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=file_path,
            tofile=file_path,
        )
    )
    if not diff_lines:
        return

    additions = sum(
        1 for dl in diff_lines if dl.startswith("+") and not dl.startswith("+++")
    )
    deletions = sum(
        1 for dl in diff_lines if dl.startswith("-") and not dl.startswith("---")
    )

    is_tty = _console.is_terminal
    output = Text()
    total_bytes = 0
    shown = 0
    for line in diff_lines:
        if shown >= _DIFF_MAX_LINES or total_bytes >= _DIFF_MAX_BYTES:
            remaining = len(diff_lines) - shown
            output.append(f"... {remaining} more lines\n", style="dim")
            break
        if line.startswith("---") or line.startswith("+++"):
            style = "bold"
        elif line.startswith("@@"):
            style = "cyan"
        elif line.startswith("-"):
            style = "red"
        elif line.startswith("+"):
            style = "green"
        else:
            style = "dim"
        encoded = line.encode("utf-8")
        budget = _DIFF_MAX_BYTES - total_bytes
        if len(encoded) > budget:
            encoded = encoded[:budget]
            line = encoded.decode("utf-8", errors="ignore")
        display = line if is_tty else f"    {line}"
        output.append(display, style=style)
        if not display.endswith("\n"):
            output.append("\n")
        total_bytes += len(encoded)
        shown += 1

    subtitle = Text()
    subtitle.append(f"+{additions}", style="green")
    subtitle.append(" / ", style="dim")
    subtitle.append(f"-{deletions}", style="red")

    if not _framed(output, title=file_path, subtitle=subtitle):
        _console.print(output, end="")


_FETCH_MAX_LINES = 30
_FETCH_MAX_BYTES = 4096


def tool_fetch(result) -> None:
    """Print a framed preview of a fetch_url result to stderr.

    Body matches the string returned to the model (success content,
    save-to-disk notice, or error). Subtitle carries status, raw size, and
    content-type when known.
    """
    if not _console.is_terminal:
        return

    body_text = result.body
    head = body_text[: _FETCH_MAX_BYTES * 2]
    lines = head.splitlines(keepends=True)
    has_tail = len(head) < len(body_text)
    output = Text()
    total_bytes = 0
    shown = 0
    truncated_inline = False
    for line in lines:
        if shown >= _FETCH_MAX_LINES or total_bytes >= _FETCH_MAX_BYTES:
            remaining = len(lines) - shown + (1 if has_tail else 0)
            output.append(f"... {remaining} more lines\n", style="dim")
            break
        encoded = line.encode("utf-8")
        budget = _FETCH_MAX_BYTES - total_bytes
        if len(encoded) > budget:
            truncated_inline = True
            encoded = encoded[:budget]
            line = encoded.decode("utf-8", errors="ignore")
        output.append(line)
        if not line.endswith("\n"):
            output.append("\n")
        total_bytes += len(encoded)
        shown += 1
    else:
        if truncated_inline or has_tail:
            output.append(f"... truncated at {_FETCH_MAX_BYTES} bytes\n", style="dim")

    parts = []
    if result.status is not None:
        parts.append(str(result.status))
    if result.raw_bytes:
        parts.append(f"{result.raw_bytes} B")
    if result.content_type:
        parts.append(result.content_type.split(";", 1)[0].strip())
    if result.saved_path:
        parts.append(f"saved {result.saved_path}")
    subtitle = Text(" · ".join(parts), style="dim") if parts else None

    is_error = result.body.startswith("error:")
    border = "red" if is_error else "dim"

    _framed(output, title=result.final_url, subtitle=subtitle, border_style=border)


def tool_web_search(query: str, outcome, *, results: int, elapsed: float) -> None:
    """One dim line under the web_search result: vendor, count, failovers."""
    if outcome.cache_hit:
        source = "cache"
    elif outcome.joined:
        source = "shared request"
    else:
        source = outcome.vendor or "no provider"
    parts = [f"{results} result{'s' if results != 1 else ''} via {source}"]
    parts.append(format_duration(elapsed))
    failovers = outcome.failovers
    if failovers:
        parts.append(f"{failovers} failover{'s' if failovers != 1 else ''}")
    tried = [f"{a.vendor} {a.outcome}" for a in outcome.attempts if a.outcome != "ok"]
    if tried:
        parts.append("tried " + ", ".join(tried))
    line = Text(f"    search: {query[:80]}", style="dim")
    line.append(f"  ({'; '.join(parts)})", style="dim")
    _console.print(line)
    for attempt in outcome.attempts:
        if attempt.outcome == "drift":
            warning(
                f"web_search: {attempt.vendor} rejected the request; "
                "its adapter may need an update"
            )


def tool_error(name: str, msg: str) -> None:
    header = Text()
    header.append(f"  \u2717 {name}", style="bold red")
    header.append(f"  {msg}", style="red")
    _console.print(header)


def tool_repair(name: str, repairs: list[dict]) -> None:
    stripped = sum(r["type"] == "strip_unknown" for r in repairs)
    if stripped:
        plural = "s" if stripped != 1 else ""
        line = Text(f"  ~ {name}", style="bold yellow")
        line.append(f"  removed {stripped} unknown parameter{plural}", style="yellow")
        _console.print(line)
    for r in repairs:
        if r["type"] == "strip_unknown":
            continue
        line = Text()
        line.append(f"  ~ {name}", style="bold yellow")
        line.append(f"  repaired: {r['type']} on {r.get('field', '?')}", style="yellow")
        _console.print(line)


def truncation_repair(tool_name: str, notes: list[str]) -> None:
    line = Text()
    line.append(f"  ~ {tool_name}", style="bold yellow")
    detail = "; ".join(notes) if notes else "repaired truncated args"
    line.append(f"  truncation repair: {detail}", style="yellow")
    _console.print(line)


def scavenged_call(tool_name: str, source: str) -> None:
    line = Text()
    line.append(f"  + {tool_name}", style="bold cyan")
    line.append(f"  scavenged from {source}", style="cyan")
    _console.print(line)


def storm_suppression(tool_name: str, count: int, reason: str) -> None:
    line = Text()
    line.append("  ⚠ Storm guard: ", style="bold yellow")
    line.append(
        f"suppressed {tool_name} (call #{count}). {reason}",
        style="yellow",
    )
    _console.print(line)


def guardrail(tool_name: str, count: int, error: str) -> None:
    line = Text()
    line.append("  \u26a0 Guardrail: ", style="bold yellow")
    line.append(
        f"{tool_name} repeated the same error {count} times. Last error: {error}",
        style="yellow",
    )
    _console.print(line)


# -- Think steps -------------------------------------------------------------


def think_step(
    number: int,
    total: int,
    text: str,
    *,
    is_revision: bool = False,
    revises_thought: int | None = None,
    branch_id: str | None = None,
    branch_from_thought: int | None = None,
) -> None:
    global _think_count

    if _think_count == 0:
        _console.print(Text("  [think]", style="yellow"))
    _think_count += 1

    line = Text()
    if is_revision and revises_thought is not None:
        line.append("  \u2502  \u2514\u2500 ", style="yellow")
        line.append(f"rev: {text}", style="dim italic")
    elif branch_id is not None and branch_from_thought is not None:
        line.append("  \u251c\u2500 ", style="yellow")
        line.append(f"[branch:{branch_id}] ", style="yellow")
        line.append(text, style="dim italic")
    else:
        line.append("  \u251c\u2500 ", style="yellow")
        line.append(text, style="dim italic")
    _console.print(line)


# -- Todo updates ------------------------------------------------------------


def todo_update(action: str, detail: str) -> None:
    prefix_map = {"add": "+1", "done": "\u2713", "remove": "-1", "cleared": "cleared"}
    tag = prefix_map.get(action, action)
    line = Text()
    line.append(f"  [todo {tag}]", style="yellow")
    line.append(f" {detail}", style="dim italic")
    _console.print(line)


def todo_list(
    items: list,
    action: str | None = None,
    changed_task: str | None = None,
    note: str | None = None,
) -> None:
    """Render the full todo checklist with an optional action annotation."""
    remaining = sum(1 for i in items if not i.done)
    header = Text()
    header.append("  [todo]", style="yellow")
    header.append(f" {remaining} remaining", style="dim")
    if note:
        header.append(f"  ({note})", style="dim italic")
    _console.print(header)
    for item in items:
        line = Text()
        is_changed = changed_task is not None and item.text == changed_task
        if item.done:
            line.append("  \u2611 ", style="dim")
            line.append(item.text, style="bold dim" if is_changed else "dim")
        else:
            line.append("  \u2610 ", style="")
            line.append(item.text, style="bold" if is_changed else "")
        _console.print(line)


# -- Assistant text ----------------------------------------------------------

_ASSISTANT_MAX_LINES = 100


class _LeftBar:
    """Renders a child renderable with a blue left-border bar (│)."""

    def __init__(self, renderable):
        self.renderable = renderable

    def __rich_console__(self, console, options):
        inner_width = max(options.max_width - 4, 20)
        inner_options = options.update_width(inner_width)
        lines = console.render_lines(self.renderable, inner_options, pad=False)
        bar = Segment("  │ ", Style(color="blue"))
        newline = Segment("\n")
        for line in lines:
            yield bar
            yield from line
            yield newline


_render_fallback_noted = False


def _note_render_fallback(exc: Exception) -> None:
    """Explain once per process why output switched to plain text.

    Markdown and Syntax import pygments lexers and styles lazily, so the
    first fenced code block can fail long after startup, typically because
    the environment was reinstalled under a running process.
    The flag is deliberately not part of reset_state(): the notice is
    about the process, not the turn.
    """
    global _render_fallback_noted
    if _render_fallback_noted:
        return
    _render_fallback_noted = True
    _console.print(
        Text(
            f"  rich rendering failed ({type(exc).__name__}: {exc}), "
            "showing plain text instead",
            style="yellow dim",
        )
    )


def assistant_text(text: str) -> None:
    src_lines = text.split("\n")
    remaining = len(src_lines) - _ASSISTANT_MAX_LINES
    if remaining > 0:
        text = "\n".join(src_lines[:_ASSISTANT_MAX_LINES])
    # Render fully before writing anything, so a failed render leaves no
    # partial output and errors from the stream itself still propagate.
    try:
        rendered = Segments(list(_console.render(_LeftBar(Markdown(text)))))
    except Exception as exc:
        _note_render_fallback(exc)
        rendered = Segments(list(_console.render(_LeftBar(Text(text)))))
    _console.print(rendered, end="")
    if remaining > 0:
        _console.print(
            Text(f"  │ ... {remaining} more lines (truncated)", style="blue dim")
        )


def repl_answer(text: str) -> None:
    """Print a REPL answer to stdout, with syntax highlighting when on a TTY.

    The answer is the one thing that must reach the user, so a rendering
    failure degrades to a plain print instead of propagating.
    Rendering happens before any write for the same reason as in
    assistant_text.
    """
    if _stdout_console.is_terminal and not _stdout_console.no_color:
        try:
            from rich.syntax import Syntax

            highlighted = Syntax(
                text,
                "markdown",
                theme="ansi_dark",
                background_color="default",
                word_wrap=True,
            )
            rendered = Segments(list(_stdout_console.render(highlighted)))
        except Exception as exc:
            _note_render_fallback(exc)
        else:
            _stdout_console.print(rendered)
            return
    print_answer(text)


def print_answer(text: str, *, flush: bool = False) -> None:
    """Print a plain answer, protecting terminals but preserving piped data."""
    if _stdout_console.is_terminal:
        text = terminal_safe_text(text)
    print(text, flush=flush)


def raw_stderr(text: str) -> None:
    """Relay external diagnostics without letting them control the terminal."""
    print(terminal_safe_text(text), end="", file=sys.stderr)


# -- Reviewer feedback -------------------------------------------------------


def review_feedback(review_round: int, text: str) -> None:
    title = Text(f"review round {review_round}", style="bold magenta")
    body = Text(text.rstrip("\n"), style="magenta")

    if not _framed(body, title=title, border_style="magenta"):
        header = Text()
        header.append(f"  [review round {review_round}] ", style="bold magenta")
        header.append("Reviewer requested changes:", style="magenta")
        _console.print(header)
        for line in text.splitlines():
            _console.print(Text(f"    {line}", style="magenta"))


def review_sending(review_round: int) -> None:
    _console.print(
        Text(
            f"  ▶ Review round {review_round}: sending answer to reviewer",
            style="bold cyan",
        )
    )


def review_accepted(review_round: int) -> None:
    _console.print(
        Text(
            f"  \u2713 Reviewer accepted the answer (round {review_round})",
            style="bold green",
        )
    )


# -- Diagnostics -------------------------------------------------------------


def info(msg: str) -> None:
    _console.print(Text(f"  {msg}", style="dim"))


model_info = info


def route(msg: str) -> None:
    _console.print(Text(f"  {msg}", style="bright_blue"))


def context_stats(label: str, tokens: int) -> None:
    _console.print(Text(f"  {label}: ~{tokens} tokens", style="dim"))


def think_summary(line: str) -> None:
    _console.print(Text(f"  {line}", style="dim"))


todo_summary = think_summary


def warning(msg: str) -> None:
    line = Text()
    line.append("  \u26a0 Warning: ", style="yellow")
    line.append(msg, style="yellow")
    _console.print(line)


def error(msg: str) -> None:
    line = Text()
    line.append("Error: ", style="bold red")
    line.append(msg, style="red")
    _console.print(line)


def quick_shell(cmd: str, returncode: int, output: str) -> None:
    title = Text(f"$ {cmd}", style="bold")
    subtitle = Text()
    if returncode == 0:
        subtitle.append("exit 0", style="green")
    else:
        subtitle.append(f"exit {returncode}", style="red")
    border_style = "dim" if returncode == 0 else "red"

    body = Text(output.rstrip("\n"))

    if not _framed(body, title=title, subtitle=subtitle, border_style=border_style):
        header = Text()
        header.append(f"  $ {cmd}", style="bold dim")
        _console.print(header)
        if output:
            _console.print(output)
        if returncode != 0:
            _console.print(Text(f"  exit {returncode}", style="red dim"))


_PHASE_COLORS: dict[str, str] = {
    "inventory": "cyan",
    "triage": "blue",
    "deep_review": "magenta",
    "verification": "yellow",
    "artifacts": "green",
}

_SEVERITY_STYLES: dict[str, str] = {
    "critical": "bold bright_red",
    "high": "bold red",
    "medium": "yellow",
    "low": "dim white",
}


def phase_color(phase_key: str) -> str:
    return _PHASE_COLORS.get(phase_key, "cyan")


def severity_style(sev: str) -> str:
    return _SEVERITY_STYLES.get((sev or "").lower(), "white")


def phase_banner(title: str, *, color: str = "cyan") -> None:
    """Print a gradient rule with a centered title in the given color."""
    _console.print()
    if _console.is_terminal:
        _console.print(_GradientRule(title))
    else:
        _console.print(Rule(title, style=color))


def bar_progress(*, transient: bool = False) -> Progress:
    """Configured Progress with spinner, bar, count, elapsed, and ETA."""
    return Progress(
        SpinnerColumn("dots", style="cyan", speed=1.2),
        TextColumn("[bold]{task.description}"),
        BarColumn(bar_width=None),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        console=_console,
        transient=transient,
        refresh_per_second=10,
        auto_refresh=False,
        expand=True,
    )


def get_console() -> Console:
    return _console


def repl_banner() -> None:
    _console.print(
        Text(
            "Type /exit or Ctrl-D to quit. Ctrl-C to interrupt, Alt+Enter to correct the model while it works; /continue to continue.",
            style="dim",
        )
    )


PROMPT_SYMBOL = "\u276f "


def repl_prompt_echo(text: str) -> None:
    """Leave the submitted prompt in scrollback once the input box is erased."""
    lines = text.split("\n")
    out = Text()
    out.append(PROMPT_SYMBOL, style="bold green")
    out.append(lines[0], style="bold")
    for line in lines[1:]:
        out.append("\n  ")
        out.append(line, style="bold")
    _console.print(out)


_LOGO = r"""
 ███████╗██╗    ██╗██╗██╗   ██╗ █████╗ ██╗
 ██╔════╝██║    ██║██║██║   ██║██╔══██╗██║
 ███████╗██║ █╗ ██║██║██║   ██║███████║██║
 ╚════██║██║███╗██║██║╚██╗ ██╔╝██╔══██║██║
 ███████║╚███╔███╔╝██║ ╚████╔╝ ██║  ██║███████╗
 ╚══════╝ ╚══╝╚══╝ ╚═╝  ╚═══╝  ╚═╝  ╚═╝╚══════╝
""".strip("\n")

_LOGO_LINES = _LOGO.split("\n")
_LOGO_MAX_LEN = max(len(ln) for ln in _LOGO_LINES)
_LOGO_ROW_COUNT = len(_LOGO_LINES)


def _animations_env_enabled() -> bool:
    """Whether ``SWIVAL_ANIMATIONS`` permits decorative animations.

    Read live on every call rather than captured at import, so a process that
    sets or clears the variable (tests, embedders) takes effect immediately.
    """
    return os.environ.get("SWIVAL_ANIMATIONS", "1").strip().lower() not in (
        "0",
        "off",
        "no",
        "false",
    )


_GRADIENT_STOPS = [
    (32, 252, 214),  # mint neon
    (0, 177, 255),  # sky laser
    (77, 96, 255),  # cobalt
    (176, 79, 255),  # ultraviolet
    (255, 65, 184),  # plasma pink
    (255, 204, 92),  # sunlit amber
]


def _lerp_color(stops: list[tuple[int, int, int]], t: float) -> tuple[int, int, int]:
    """Interpolate between color stops at position t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    n = len(stops) - 1
    idx = min(int(t * n), n - 1)
    local_t = (t * n) - idx
    r0, g0, b0 = stops[idx]
    r1, g1, b1 = stops[idx + 1]
    return (
        int(r0 + (r1 - r0) * local_t),
        int(g0 + (g1 - g0) * local_t),
        int(b0 + (b1 - b0) * local_t),
    )


def _blend_white(r: int, g: int, b: int, w: float) -> tuple[int, int, int]:
    """Blend an RGB color toward white by weight *w* in [0, 1]."""
    return (
        int(r + (255 - r) * w),
        int(g + (255 - g) * w),
        int(b + (255 - b) * w),
    )


# prompt_toolkit keeps every style it has drawn for the rest of the session, so animated colors are snapped to a fixed set.
_GLOW_HUES = 48
_GLOW_LEVELS = 16


@functools.lru_cache(maxsize=None)
def _glow_style_step(hue: int, level: int, bold: bool) -> Style:
    r, g, b = _lerp_color(_GRADIENT_STOPS, hue / _GLOW_HUES)
    r, g, b = _blend_white(r, g, b, level / _GLOW_LEVELS)
    return Style(color=f"rgb({r},{g},{b})", bold=bold)


def glow_style(position: float, white: float = 0.0, bold: bool = False) -> Style:
    """Gradient color at *position* (wrapping around), lightened toward white by *white* in [0, 1]."""
    hue = min(int((position % 1.0) * _GLOW_HUES), _GLOW_HUES - 1)
    level = round(min(max(white, 0.0), 1.0) * _GLOW_LEVELS)
    return _glow_style_step(hue, level, bold)


def _logo_cell_color(row_idx: int, col_idx: int) -> tuple[int, int, int]:
    """Gradient color for one logo cell, biased mostly by column."""
    col_t = col_idx / max(_LOGO_MAX_LEN - 1, 1)
    row_t = row_idx / max(_LOGO_ROW_COUNT - 1, 1)
    return _lerp_color(_GRADIENT_STOPS, (col_t * 0.82) + (row_t * 0.18))


def _logo_text() -> Text:
    """Build the static gradient logo as a Text."""
    text = Text()
    for row_idx, row in enumerate(_LOGO_LINES):
        padded = row.ljust(_LOGO_MAX_LEN)
        for col_idx, ch in enumerate(padded):
            r, g, b = _logo_cell_color(row_idx, col_idx)
            text.append(ch, style=Style(color=f"rgb({r},{g},{b})", bold=True))
        text.append("\n")
    return text


def _gradient_rule_text(phase: float = 0.0) -> Text:
    """A full-width horizontal rule colored from the splash gradient.

    *phase* shifts the gradient sideways (wrapping), so animating it across a
    few cycles makes the colors appear to flow before they settle.
    """
    return _gradient_line(_GRADIENT_STOPS, phase)


def _stderr_is_interactive() -> bool:
    """True only when the stderr stream is a genuine interactive terminal.

    Distinct from :pyattr:`Console.is_terminal`, which is also true when
    ``--color`` forces terminal output so ANSI survives a pipe into a file.
    Animations need a real TTY: otherwise their ``Live`` control sequences and
    frame delays would leak into redirected or scripted output.
    """
    try:
        return bool(_console.file.isatty())
    except Exception:
        return False


def animations_enabled() -> bool:
    """Whether the decorative REPL animations should play.

    Requires a genuine interactive terminal with color, and the
    ``SWIVAL_ANIMATIONS`` env var unset or truthy (set it to ``0``/``off``/
    ``no``/``false`` to disable). Forcing color for a pipe (``--color`` into a
    file) does not enable animations: a real TTY is required.
    """
    return (
        _animations_env_enabled()
        and _console.is_terminal
        and not _console.no_color
        and _stderr_is_interactive()
    )


def repl_splash(
    model: str = "",
    provider: str = "",
    workspace: str = "",
) -> None:
    """Print a colorful startup splash banner to stderr."""
    if not _console.is_terminal:
        return

    _console.print()
    _console.print(_logo_text(), end="")
    try:
        from importlib import metadata

        _version = metadata.version("swival")
    except Exception:
        _version = ""
    banner_line = Text("  https://swival.dev", style="dim")
    if _version:
        banner_line.append(f"  v{_version}", style="dim")
    _console.print(banner_line)

    if model or provider or workspace:
        info_line = Text()
        if model:
            info_line.append("  model: ", style="dim")
            info_line.append(model, style="cyan")
        if provider:
            if model:
                info_line.append(" · ", style="dim")
            info_line.append("provider: ", style="dim")
            info_line.append(provider, style="cyan")
        if workspace:
            if model or provider:
                info_line.append(" · ", style="dim")
            info_line.append("workspace: ", style="dim")
            info_line.append(workspace, style="cyan")
        _console.print(info_line)

    _console.print(_gradient_rule_text())


# -- External servers (MCP / A2A) --------------------------------------------


def _server_start(kind: str, name: str, tool_count: int) -> None:
    line = Text()
    line.append(f"  {kind} {name}", style="cyan")
    line.append(f"  {tool_count} tool(s)", style="dim")
    _console.print(line)


def _server_error(kind: str, name: str, error: str) -> None:
    line = Text()
    line.append(f"  {kind} {name}", style="bold red")
    line.append(f"  {error}", style="red")
    _console.print(line)


def mcp_server_start(name: str, tool_count: int) -> None:
    _server_start("MCP", name, tool_count)


def mcp_server_error(name: str, error: str) -> None:
    _server_error("MCP", name, error)


def a2a_server_start(name: str, tool_count: int) -> None:
    _server_start("A2A", name, tool_count)


def a2a_server_error(name: str, error: str) -> None:
    _server_error("A2A", name, error)
