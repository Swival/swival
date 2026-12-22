"""Parallel subagent support: spawn independent agent loops in threads."""

import threading
import time
from contextlib import ExitStack
from collections.abc import Callable
from dataclasses import dataclass, field

from . import fmt
from ._msg import RECAP_MARKER, _msg_role, _msg_content
from .thinking import ThinkingState
from .todo import TodoState
from .snapshot import SnapshotState
from .tracker import FileAccessTracker


_SUBAGENT_TOOLS = {"spawn_subagent", "check_subagents"}
_PARENT_ONLY_TOOLS = {"complete_goal"}
_SUBAGENT_OMITTED_TOOLS = _SUBAGENT_TOOLS | _PARENT_ONLY_TOOLS
_MAX_CONCURRENT = 4
_WAIT_TIMEOUT = 60
_WAIT_POLL_INTERVAL = 0.25
_COLLECT_TIMEOUT = 300
_COLLECT_UPDATE_INTERVAL = 15


def _collect_timeout_description() -> str:
    return f"Timeout in seconds for 'collect' (default: {_COLLECT_TIMEOUT:g})."


# Keys from loop_kwargs that represent per-run mutable state or
# non-shareable resources. Excluded when building the subagent template.
SA_TEMPLATE_EXCLUDE = frozenset(
    {
        "thinking_state",
        "todo_state",
        "snapshot_state",
        "goal_state",
        "file_tracker",
        "compaction_state",
        "cache",
        "cancel_flag",
        "event_callback",
        "report",
        "session",
    }
)

SPAWN_SUBAGENT_TOOL = {
    "type": "function",
    "function": {
        "name": "spawn_subagent",
        "description": (
            "Launch an independent subagent to work on a task in parallel. "
            "The subagent has access to all file and search tools but cannot spawn "
            "its own subagents. Use for tasks that are independent of your current "
            "work. Returns a subagent ID for tracking."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": (
                        "Complete task description. Include all necessary context "
                        "— the subagent has no access to your conversation history."
                    ),
                },
                "max_turns": {
                    "type": "integer",
                    "description": "Maximum turns for the subagent (default: 30).",
                    "default": 30,
                },
                "system_hint": {
                    "type": "string",
                    "description": (
                        "Optional extra instructions prepended to the subagent's "
                        "system prompt."
                    ),
                },
            },
            "required": ["task"],
        },
    },
}

CHECK_SUBAGENTS_TOOL = {
    "type": "function",
    "function": {
        "name": "check_subagents",
        "description": (
            "Check status of spawned subagents. Returns status "
            "(running/done/failed/cancelled) and results for completed subagents. "
            "Use 'collect' action to block until a specific subagent finishes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["poll", "collect", "cancel"],
                    "description": (
                        "poll: status of all subagents. "
                        "collect: block until one finishes. "
                        "cancel: cancel a subagent."
                    ),
                    "default": "poll",
                },
                "subagent_id": {
                    "type": "string",
                    "description": "Required for 'collect' and 'cancel' actions.",
                },
                "timeout": {
                    "type": "number",
                    "description": _collect_timeout_description(),
                },
            },
            "required": [],
        },
    },
}


def set_collect_timeout(seconds: float) -> None:
    """Change the default 'collect' wait, and the schema text that tells the model about it. Meant for benchmarks; call it before the tools are built."""
    global _COLLECT_TIMEOUT
    if seconds <= 0:
        raise ValueError(f"collect timeout must be > 0, got {seconds}")
    _COLLECT_TIMEOUT = seconds
    timeout = CHECK_SUBAGENTS_TOOL["function"]["parameters"]["properties"]["timeout"]
    timeout["description"] = _collect_timeout_description()


class _CompositeCancelFlag:
    """Event-like object that is 'set' when either constituent flag is set."""

    def __init__(
        self,
        parent_flag: threading.Event | None,
        own_flag: threading.Event,
    ):
        self._parent = parent_flag
        self._own = own_flag

    def is_set(self) -> bool:
        return self._own.is_set() or (
            self._parent is not None and self._parent.is_set()
        )

    def set(self):
        self._own.set()

    def wait(self, timeout=None):
        deadline = time.monotonic() + timeout if timeout else None
        while True:
            if self.is_set():
                return True
            remaining = (deadline - time.monotonic()) if deadline else 0.05
            if remaining <= 0:
                return self.is_set()
            self._own.wait(min(remaining, 0.05))


@dataclass(frozen=True)
class SpawnRoute:
    """The profile routing picked for one subagent."""

    # Loop kwargs the worker uses instead of the template's.
    runtime: dict
    # Called on the worker thread when the task fails, with the error and
    # the session_id its requests carried.
    on_failure: Callable[[Exception, str], None] | None = None


@dataclass
class SubagentHandle:
    id: str
    task: str
    thread: threading.Thread | None = None
    result: str | None = None
    error: str | None = None
    exhausted: bool = False
    cancelled: bool = False
    collected: bool = False  # the parent got the result, so we can forget it
    cancel_flag: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def status(self) -> str:
        if not self.done.is_set():
            return "running"
        if self.error:
            return "failed"
        if self.cancelled:
            return "cancelled"
        return "done"


class SubagentManager:
    """Manages parallel subagent threads."""

    def __init__(
        self,
        loop_kwargs_template: dict,
        tools: list,
        resolved_system_content: str | None,
        parent_cancel_flag: threading.Event | None,
        verbose: bool,
        notify_user: Callable[[str], None] | None = None,
        proactive_summaries: bool = False,
        resolved_system_spans: list | None = None,
        router: Callable[[str, str], SpawnRoute | None] | None = None,
    ):
        self._template = loop_kwargs_template
        # Picks the profile for each new subagent from its task and system
        # prompt, returning a SpawnRoute, or None to use the template as is.
        # It never changes the template itself.
        self.router = router
        omitted = set(_SUBAGENT_OMITTED_TOOLS)
        # A worker without the parent's search policy can't use the tool.
        if loop_kwargs_template.get("web_search_policy") is None:
            omitted.add("web_search")
        self._tools = [
            t for t in tools if t.get("function", {}).get("name") not in omitted
        ]
        self._system_content = resolved_system_content
        self._system_spans = resolved_system_spans or []
        self._parent_cancel_flag = parent_cancel_flag
        self._handles: dict[str, SubagentHandle] = {}
        self._counter = 0
        self._verbose = verbose
        self._notify_user = notify_user
        self._proactive_summaries = proactive_summaries
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(_MAX_CONCURRENT)

    @property
    def running_count(self) -> int:
        with self._lock:
            return sum(1 for h in self._handles.values() if not h.done.is_set())

    def _notify(self, msg: str) -> None:
        # A broken progress note must not break the wait it reports on.
        try:
            if self._notify_user is not None:
                self._notify_user(msg)
            elif self._verbose:
                fmt.info(msg)
        except Exception:
            pass

    def _parent_cancelled(self) -> bool:
        return (
            self._parent_cancel_flag is not None and self._parent_cancel_flag.is_set()
        )

    def spawn(
        self,
        task: str,
        *,
        max_turns: int | None = None,
        system_hint: str | None = None,
    ) -> str:
        # Try to acquire a capacity slot immediately. If all slots are taken,
        # notify the user and wait. spawn() runs on the main tool-dispatch thread,
        # so blocking here (up to _WAIT_TIMEOUT seconds) is intentional — the agent
        # loop pauses until a slot opens or the deadline expires.
        if not self._slots.acquire(blocking=False):
            self._notify(
                f"All {_MAX_CONCURRENT} background agents are already running; "
                f"waiting up to {_WAIT_TIMEOUT}s for one to finish before starting another."
            )
            # Cancellation-aware polling — mirrors _CompositeCancelFlag.wait().
            deadline = time.monotonic() + _WAIT_TIMEOUT
            acquired = False
            wait_cancelled = False
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if self._parent_cancelled():
                    wait_cancelled = True
                    break
                if self._slots.acquire(
                    blocking=True, timeout=min(_WAIT_POLL_INTERVAL, remaining)
                ):
                    acquired = True
                    break
            if wait_cancelled:
                return "error: subagent spawn cancelled while waiting for capacity"
            if not acquired:
                return (
                    f"error: all {_MAX_CONCURRENT} background agents are still running after "
                    f"waiting {_WAIT_TIMEOUT}s. Try spawning another subagent later."
                )

        with self._lock:
            if len(self._handles) > _MAX_CONCURRENT * 4:
                self._handles = {
                    k: v for k, v in self._handles.items() if not v.collected
                }
            self._counter += 1
            sid = f"sub_{self._counter}"

        route = None
        if self.router is not None:
            try:
                system, _offset = _build_subagent_system(
                    self._system_content, system_hint
                )
                route = self.router(task, system)
            except BaseException:
                self._slots.release()
                raise

        own_cancel = threading.Event()
        composite_cancel = _CompositeCancelFlag(self._parent_cancel_flag, own_cancel)
        handle = SubagentHandle(id=sid, task=task, cancel_flag=own_cancel)
        t = threading.Thread(
            target=_subagent_thread_fn,
            args=(
                handle,
                self._template,
                self._tools,
                task,
                30 if max_turns is None else max_turns,
                system_hint,
                self._system_content,
                composite_cancel,
                self._slots,
                self._proactive_summaries,
            ),
            kwargs={"system_spans": self._system_spans, "route": route},
            name=f"swival-subagent-{sid}",
            daemon=True,
        )
        handle.thread = t
        with self._lock:
            self._handles[sid] = handle
        t.start()
        return f"Background agent {sid} is ready."

    def poll(self) -> str:
        with self._lock:
            handles = list(self._handles.values())
        if not handles:
            return "No subagents."
        lines = []
        for h in handles:
            st = h.status
            line = f"{h.id}: {st}"
            if st == "done" and h.result is not None:
                preview = h.result[:500]
                if len(h.result) > 500:
                    preview += "... [truncated, use collect to get full result]"
                line += f"\n  Result: {preview}"
            elif st == "failed":
                line += f"\n  Error: {h.error}"
            lines.append(line)
        return "\n".join(lines)

    def collect(self, subagent_id: str, *, timeout: float | None = None) -> str:
        with self._lock:
            handle = self._handles.get(subagent_id)
        if handle is None:
            return f"error: unknown subagent {subagent_id!r}"
        t = timeout if timeout is not None else _COLLECT_TIMEOUT
        wait_error = self._wait_for(handle, t)
        if wait_error is not None:
            return wait_error
        handle.collected = True
        if handle.error:
            return handle.error
        if handle.cancelled and handle.result is None:
            return f"error: subagent {subagent_id} was cancelled"
        if handle.exhausted and handle.result is None:
            return (
                f"error: subagent {subagent_id} exhausted max turns without an answer"
            )
        return handle.result or "(no result)"

    def _wait_for(self, handle: SubagentHandle, timeout: float) -> str | None:
        """Wait with a transient terminal status and periodic API notifications."""
        start = time.monotonic()
        deadline = start + timeout
        next_update = None
        live = self._verbose and fmt.get_console().is_terminal
        update = None
        last_label = None
        with ExitStack() as display:
            while True:
                # Read the clock first, so completion at the deadline wins.
                now = time.monotonic()
                if handle.done.is_set():
                    return None
                if now >= deadline:
                    return f"error: subagent {handle.id} still running after {timeout}s timeout"
                if self._parent_cancelled():
                    return f"error: cancelled while waiting for subagent {handle.id}"
                if live:
                    running = self.running_count
                    agents = "agent" if running == 1 else "agents"
                    label = f"Waiting for {handle.id} · {running} {agents} working"
                    if update is None:
                        update = display.enter_context(fmt.step_spinner(label))
                    elif label != last_label:
                        update(label)
                    last_label = label
                if next_update is None:
                    if self._notify_user is not None or not live:
                        self._notify(
                            f"Waiting for subagent {handle.id} to finish (up to {timeout:g}s)."
                        )
                    next_update = now + _COLLECT_UPDATE_INTERVAL
                elif now >= next_update and self._notify_user is not None:
                    running = self.running_count
                    working = (
                        "1 background agent is"
                        if running == 1
                        else f"{running} background agents are"
                    )
                    self._notify(
                        f"Still waiting for subagent {handle.id} after "
                        f"{int(now - start)}s; {working} working."
                    )
                    next_update = now + _COLLECT_UPDATE_INTERVAL
                handle.done.wait(min(_WAIT_POLL_INTERVAL, deadline - now))

    def cancel(self, subagent_id: str) -> str:
        with self._lock:
            handle = self._handles.get(subagent_id)
        if handle is None:
            return f"error: unknown subagent {subagent_id!r}"
        handle.cancel_flag.set()
        return f"Cancellation signal sent to {subagent_id}."

    def cancel_all(self) -> None:
        with self._lock:
            handles = list(self._handles.values())
        for h in handles:
            h.cancel_flag.set()

    def shutdown(self, timeout: float = 60) -> None:
        with self._lock:
            if not self._handles:
                return
        self.cancel_all()
        deadline = time.monotonic() + timeout
        stragglers = []
        with self._lock:
            handles = list(self._handles.values())
        for handle in handles:
            remaining = max(0, deadline - time.monotonic())
            if handle.thread is not None:
                handle.thread.join(timeout=remaining)
                if handle.thread.is_alive():
                    stragglers.append(handle)
        for handle in stragglers:
            if self._verbose:
                fmt.warning(
                    f"Subagent {handle.id} still running after {timeout}s, "
                    "waiting for it to finish..."
                )
            if handle.thread is not None:
                handle.thread.join()

    def fresh_copy(self) -> "SubagentManager":
        return SubagentManager(
            loop_kwargs_template=self._template,
            tools=self._tools,  # already filtered; __init__ re-filters idempotently
            resolved_system_content=self._system_content,
            parent_cancel_flag=threading.Event(),
            verbose=self._verbose,
            notify_user=self._notify_user,
            proactive_summaries=self._proactive_summaries,
            resolved_system_spans=self._system_spans,
            router=self.router,
        )


def _build_subagent_system(
    parent_system: str | None, system_hint: str | None
) -> tuple[str, int]:
    """Prefix the parent prompt for a child agent.

    Returns the text and the offset where the parent prompt starts, so the
    parent's recorded regions can be moved with it instead of being looked for
    again in the child.
    """
    preamble = (
        "You are a subagent working on a specific task within a larger project. "
        "Complete the task and provide your final answer. Be concise and focused. "
        "Do not ask questions — work autonomously with the information provided."
    )
    parts = [preamble]
    if system_hint:
        parts.append(system_hint)
    prefix = "\n\n".join(parts)
    if not parent_system:
        return prefix, len(prefix)
    return prefix + "\n\n" + parent_system, len(prefix) + 2


def _subagent_thread_fn(
    handle: SubagentHandle,
    template: dict,
    tools: list,
    task: str,
    max_turns: int,
    system_hint: str | None,
    system_content: str | None,
    composite_cancel: _CompositeCancelFlag,
    slot: threading.Semaphore,
    proactive_summaries: bool = False,
    *,
    system_spans: list | None = None,
    route: SpawnRoute | None = None,
):
    session_id = None
    try:
        from .agent import run_agent_loop, CompactionState
        import uuid

        thinking_state = ThinkingState(verbose=False)
        todo_state = TodoState(verbose=False)
        snapshot_state = SnapshotState(verbose=False)
        file_tracker = FileAccessTracker()

        full_system, parent_offset = _build_subagent_system(system_content, system_hint)
        from . import prompt_spans

        sys_msg: dict = {"role": "system", "content": full_system}
        prompt_spans.set_spans(
            sys_msg, prompt_spans.shift(system_spans or [], parent_offset)
        )
        messages: list[dict] = [sys_msg]
        messages.append({"role": "user", "content": task})

        kwargs = {**template, **(route.runtime if route is not None else {})}
        session_id = str(uuid.uuid4())
        kwargs["llm_kwargs"] = {
            **kwargs.get("llm_kwargs", {}),
            "session_id": session_id,
        }
        if route is not None:
            from .agent import _responses

            # Routing judges this worker by its responses, so count them.
            _responses(session_id)
        if template.get("deferred_tools") is not None:
            kwargs["deferred_tools"] = template["deferred_tools"].fresh()
        kwargs.update(
            thinking_state=thinking_state,
            todo_state=todo_state,
            snapshot_state=snapshot_state,
            goal_state=None,
            file_tracker=file_tracker,
            max_turns=max_turns,
            verbose=False,
            continue_here=False,
            cancel_flag=composite_cancel,
            report=None,
            compaction_state=CompactionState() if proactive_summaries else None,
            turn_offset=0,
            cache=None,
            is_subagent=True,
        )

        cancel_before = composite_cancel.is_set()
        answer, exhausted = run_agent_loop(messages, tools, **kwargs)
        # Sample immediately after return to minimize the window for
        # a late cancel_all() to set the flag between return and read.
        cancel_observed = composite_cancel.is_set()
        handle.result = answer
        handle.exhausted = exhausted
        if cancel_before or cancel_observed:
            handle.cancelled = True
    except Exception as e:
        from .report import ContextOverflowError

        if route is not None and route.on_failure is not None and session_id:
            try:
                route.on_failure(e, session_id)
            except Exception:
                pass

        if isinstance(e, ContextOverflowError):
            last_text = None
            for m in reversed(messages):
                if _msg_role(m) == "assistant":
                    c = _msg_content(m)
                    if c and not c.startswith(RECAP_MARKER):
                        last_text = c
                        break
            if last_text:
                handle.result = last_text
            else:
                handle.error = (
                    "error: subagent context window exceeded after compaction. "
                    "The task may be too large for the current model's context."
                )
        else:
            handle.error = f"error: subagent crashed: {e}"
    finally:
        if session_id is not None:
            from .agent import _forget_responses

            _forget_responses(session_id)
        handle.done.set()
        slot.release()
