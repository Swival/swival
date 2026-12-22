"""String replacement engine for the edit_file tool.

Provides a single public function `replace()` that finds and replaces text
in file content using multi-pass matching: exact first, then line-trimmed,
then Unicode-normalized.
"""

from __future__ import annotations

import difflib
import re


# ---------------------------------------------------------------------------
# Unicode normalization (moved from patch.py)
# ---------------------------------------------------------------------------

_UNICODE_SINGLE_QUOTES = re.compile(r"[\u2018\u2019\u201a\u201b]")
_UNICODE_DOUBLE_QUOTES = re.compile(r"[\u201c\u201d\u201e\u201f]")
_UNICODE_DASHES = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015]")


def _normalize_unicode(s: str) -> str:
    """Normalize Unicode punctuation to ASCII equivalents."""
    s = _UNICODE_SINGLE_QUOTES.sub("'", s)
    s = _UNICODE_DOUBLE_QUOTES.sub('"', s)
    s = _UNICODE_DASHES.sub("-", s)
    s = s.replace("\u2026", "...")
    s = s.replace("\u00a0", " ")
    return s


# ---------------------------------------------------------------------------
# Span helpers
# ---------------------------------------------------------------------------


def _exact_match_spans(content: str, old_string: str) -> list[tuple[int, int]]:
    """Return all non-overlapping (start, end) spans of exact matches."""
    spans = []
    start = 0
    step = len(old_string) or 1
    while True:
        idx = content.find(old_string, start)
        if idx == -1:
            break
        spans.append((idx, idx + len(old_string)))
        start = idx + step
    return spans


def _line_at_offset(content: str, offset: int) -> int:
    """Return the 1-based line number for a character offset.

    Uses ``splitlines`` semantics to agree with read_file and grep output.
    """
    if content[offset - 1 : offset + 1] == "\r\n":
        offset -= 1
    return len((content[:offset] + "x").splitlines())


def _span_lines(content: str, start: int, end: int) -> tuple[int, int]:
    """Return (first_line, last_line) as 1-based line numbers for a span."""
    first = _line_at_offset(content, start)
    last = _line_at_offset(content, max(start, end - 1))
    return first, last


# Every character str.splitlines() breaks on, so line boundaries agree with
# read_file and grep.
_LINE_BREAK_RE = re.compile("[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def _clipped_line_at(content: str, span: tuple[int, int], cap: int) -> int | None:
    """Return the 1-based line where *span* stops at a display cutoff, else None.

    read_file and grep show only the first *cap* characters of a longer line.
    A span whose final line segment is exactly that visible prefix was most
    likely copied from such output, and replacing it would keep the unseen
    rest of the line.
    """
    start, end = span
    line_start = end - cap
    if line_start < start:
        return None
    if end >= len(content) or _LINE_BREAK_RE.match(content, end):
        return None
    if line_start > 0 and not _LINE_BREAK_RE.match(content, line_start - 1):
        return None
    if _LINE_BREAK_RE.search(content, line_start, end):
        return None
    return _line_at_offset(content, line_start)


# ---------------------------------------------------------------------------
# Line-level fuzzy matching helpers
# ---------------------------------------------------------------------------


def _prepare_fuzzy(
    content: str, old_string: str, normalize=None
) -> tuple[list[str], list[str], int, object]:
    """Shared prep for fuzzy matching: split lines, apply normalize + strip."""
    content_lines = content.split("\n")
    old_lines = old_string.split("\n")
    if old_string.endswith("\n"):
        # A trailing newline ends the last line; it is not an extra empty line.
        old_lines.pop()
    prep = normalize or (lambda s: s)
    prepped_old = [prep(line.strip()) for line in old_lines]
    return content_lines, prepped_old, len(old_lines), prep


def _fuzzy_match_indices(content_lines, prepped_old, old_len, prep):
    """Yield starting line indices where old_string fuzzy-matches."""
    for i in range(len(content_lines) - old_len + 1):
        if all(
            prep(content_lines[i + j].strip()) == prepped_old[j] for j in range(old_len)
        ):
            yield i


def _fuzzy_match_spans(
    content: str, old_string: str, normalize=None
) -> list[tuple[int, int]]:
    """Return (start, end) character-offset spans for fuzzy matches."""
    content_lines, prepped_old, old_len, prep = _prepare_fuzzy(
        content, old_string, normalize
    )
    if old_len == 0:
        return []
    spans = []
    for i in _fuzzy_match_indices(content_lines, prepped_old, old_len, prep):
        start = sum(len(content_lines[k]) + 1 for k in range(i))
        if start == len(content):
            break
        end = start + sum(len(content_lines[i + k]) + 1 for k in range(old_len))
        if not old_string.endswith("\n") and end > 0 and end <= len(content) + 1:
            end -= 1
        spans.append((start, min(end, len(content))))
    return spans


def _absorb_trailing_newline(
    content: str, end: int, old_string: str, new_string: str
) -> int:
    if (
        old_string
        and not old_string.endswith("\n")
        and new_string.endswith("\n")
        and end < len(content)
        and content[end] == "\n"
    ):
        # Adding only a newline is a request for a blank line.
        if new_string == old_string + "\n" and content.endswith(old_string, 0, end):
            return end
        return end + 1
    return end


def _replace_span(
    content: str,
    span: tuple[int, int],
    new_string: str,
    old_string: str = "",
) -> str:
    start, end = span
    end = _absorb_trailing_newline(content, end, old_string, new_string)
    return content[:start] + new_string + content[end:]


def _apply_spans(
    content: str,
    spans: list[tuple[int, int]],
    new_string: str,
    old_string: str,
) -> str:
    """Replace sorted, non-overlapping spans of *content*, left to right."""
    parts: list[str] = []
    i = 0
    for start, end in spans:
        parts.append(content[i:start])
        parts.append(new_string)
        i = _absorb_trailing_newline(content, end, old_string, new_string)
    parts.append(content[i:])
    return "".join(parts)


def _replace_all_exact_spans(
    content: str, old_string: str, new_string: str
) -> list[tuple[int, int]]:
    """Return every exact match replace_all rewrites, left to right.

    The search resumes after a newline absorbed by the previous match, as
    _apply_spans will consume it.
    """
    spans: list[tuple[int, int]] = []
    i = 0
    while (idx := content.find(old_string, i)) != -1:
        end = idx + len(old_string)
        spans.append((idx, end))
        i = _absorb_trailing_newline(content, end, old_string, new_string)
    return spans


def _non_overlapping(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    kept: list[tuple[int, int]] = []
    last_end = -1
    for start, end in spans:
        if start >= last_end:
            kept.append((start, end))
            last_end = end
    return kept


def _replace_all_fuzzy(
    content: str,
    spans: list[tuple[int, int]],
    new_string: str,
    old_string: str,
) -> str:
    """Replace all fuzzy matches.

    Spans are found once and applied right-to-left; re-scanning after each
    replacement would loop forever when ``new_string`` fuzzy-matches
    ``old_string``.
    """
    result = content
    for span in reversed(spans):
        result = _replace_span(result, span, new_string, old_string)
    return result


# ---------------------------------------------------------------------------
# Line-number filtering
# ---------------------------------------------------------------------------

_MAX_CANDIDATE_LINES = 5
_CLOSEST_MATCH_RATIO_THRESHOLD = 0.55
_CLOSEST_MATCH_LINE_DISPLAY_CAP = 200
_CLOSEST_MATCH_MAX_FILE_LINES = 5000


def _truncate_display(s: str, cap: int = _CLOSEST_MATCH_LINE_DISPLAY_CAP) -> str:
    return s if len(s) <= cap else s[:cap] + "…"


def _closest_match(
    content: str, old_string: str
) -> tuple[int, list[str], float] | None:
    """Find the line window in *content* most similar to *old_string*.

    Returns (1-based start line, window lines, similarity ratio), or None
    when *old_string* is empty/whitespace, when the file is too short or
    too long, or when no window meets the similarity threshold.

    Single-line needles use character-granular SequenceMatcher (so typos
    inside the line still rank well). Multi-line needles use line-granular
    matching on tuples of stripped lines — much faster on large files,
    and well-suited to "one line off in a block" diagnostics.
    """
    old_lines = old_string.split("\n")
    stripped_old = [line.strip() for line in old_lines]
    if not any(stripped_old):
        return None
    content_lines = content.split("\n")
    if len(content_lines) > _CLOSEST_MATCH_MAX_FILE_LINES:
        return None
    window_size = len(old_lines)
    if len(content_lines) < window_size:
        return None
    threshold = _CLOSEST_MATCH_RATIO_THRESHOLD
    best: tuple[int, list[str], float] | None = None

    if window_size == 1:
        matcher = difflib.SequenceMatcher(a=stripped_old[0], autojunk=False)
        for i, line in enumerate(content_lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            matcher.set_seq2(stripped)
            if matcher.real_quick_ratio() < threshold:
                continue
            if matcher.quick_ratio() < threshold:
                continue
            ratio = matcher.ratio()
            if best is None or ratio > best[2]:
                best = (i, [line], ratio)
    else:
        stripped_content = [line.strip() for line in content_lines]
        needle = tuple(stripped_old)
        matcher = difflib.SequenceMatcher(a=needle, autojunk=False)
        for i in range(len(content_lines) - window_size + 1):
            hay = tuple(stripped_content[i : i + window_size])
            matcher.set_seq2(hay)
            if matcher.real_quick_ratio() < threshold:
                continue
            if matcher.quick_ratio() < threshold:
                continue
            ratio = matcher.ratio()
            if best is None or ratio > best[2]:
                best = (i + 1, content_lines[i : i + window_size], ratio)

    if best is None or best[2] < threshold:
        return None
    return best


def _format_closest_match_block(old_string: str, content: str) -> str:
    m = _closest_match(content, old_string)
    if m is None:
        return ""
    start, window, ratio = m
    old_lines = old_string.split("\n")
    if len(old_lines) == 1 and len(window) == 1:
        return (
            f"\nclosest line in file (line {start}, similarity {ratio:.2f}):"
            f"\n  your old_string: {_truncate_display(old_string)!r}"
            f"\n  actual in file:  {_truncate_display(window[0])!r}"
        )
    end = start + len(window) - 1
    body = [
        f"closest window in file (lines {start}-{end}, similarity {ratio:.2f}):",
        "  your old_string:",
    ]
    body.extend("    " + _truncate_display(line) for line in old_lines)
    body.append("  actual in file:")
    body.extend("    " + _truncate_display(line) for line in window)
    return "\n" + "\n".join(body)


def _line_snippet_at(content: str, offset: int, cap: int = 80) -> str:
    nl_before = content.rfind("\n", 0, offset)
    nl_after = content.find("\n", offset)
    start = nl_before + 1 if nl_before != -1 else 0
    end = nl_after if nl_after != -1 else len(content)
    return _truncate_display(content[start:end], cap)


def _filter_by_line(
    spans: list[tuple[int, int]],
    content: str,
    line_number: int,
) -> tuple[list[tuple[int, int]], list[int]]:
    """Filter spans to those intersecting *line_number*.

    Returns (matching_spans, all_candidate_lines).
    """
    matching = []
    candidate_lines: list[int] = []
    for s, e in spans:
        first, last = _span_lines(content, s, e)
        candidate_lines.append(first)
        if first <= line_number <= last:
            matching.append((s, e))
    return matching, candidate_lines


def _span_contains(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1]


def _stale_line_fallback(
    spans: list[tuple[int, int]],
) -> tuple[int, int] | None:
    """Return the lone span to edit when a stale line_number missed every
    strict match but old_string still resolves to one location.

    Dedup is by containment, not overlap: the same logical match nests across
    passes (the exact substring sits inside the enclosing whole-line fuzzy or
    Unicode span), while distinct matches never nest, so overlapping-but-separate
    targets stay distinct and block auto-apply. Returns None when zero or several
    distinct matches survive, leaving the caller to raise its usual error.
    """
    kept: list[tuple[int, int]] = []
    for span in spans:
        if not any(_span_contains(span, k) or _span_contains(k, span) for k in kept):
            kept.append(span)
    return kept[0] if len(kept) == 1 else None


def _format_candidate_lines(lines: list[int]) -> str:
    """Format candidate line numbers for error messages."""
    unique = sorted(set(lines))
    if len(unique) <= _MAX_CANDIDATE_LINES:
        return ", ".join(str(n) for n in unique)
    return ", ".join(str(n) for n in unique[:_MAX_CANDIDATE_LINES]) + ", ..."


def _select_spans(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
    line_number: int | None,
) -> tuple[str, list[tuple[int, int]]]:
    """Return the matching pass and the spans the edit will replace.

    The pass is "stale_line" when a stale line_number fell back to the only
    match. Spans are sorted and non-overlapping.
    Raises the ValueErrors documented on replace().
    """
    any_candidates_found = False
    all_candidate_lines: list[int] = []
    fallback_spans: list[tuple[int, int]] = []

    passes: list[tuple[str, object]] = [
        ("exact", None),
        ("fuzzy", None),
        ("unicode", _normalize_unicode),
    ]

    for pass_name, normalize in passes:
        if pass_name == "exact":
            spans = _exact_match_spans(content, old_string)
        else:
            spans = _fuzzy_match_spans(content, old_string, normalize=normalize)
        if not spans:
            continue

        any_candidates_found = True

        if replace_all:
            if pass_name == "exact":
                return pass_name, _replace_all_exact_spans(
                    content, old_string, new_string
                )
            return pass_name, _non_overlapping(spans)

        if line_number is not None:
            matching, cand_lines = _filter_by_line(spans, content, line_number)
            all_candidate_lines.extend(cand_lines)
            if len(matching) == 1:
                return pass_name, matching
            if len(matching) > 1:
                raise ValueError(
                    f"multiple matches on line {line_number}; "
                    f"add more context to old_string"
                )
            fallback_spans.extend(spans)
            continue

        if len(spans) == 1:
            return pass_name, spans

        line_nos = [_span_lines(content, s, e)[0] for s, e in spans]
        all_candidate_lines.extend(line_nos)
        shown = list(zip(line_nos, spans))[:_MAX_CANDIDATE_LINES]
        extra = len(spans) - len(shown)
        snippet_block = "\nmatches at:\n" + "\n".join(
            f"  line {n}: {_line_snippet_at(content, s)!r}" for n, (s, _e) in shown
        )
        if extra > 0:
            snippet_block += f"\n  ... and {extra} more"
        raise ValueError(
            f"multiple matches ({len(spans)} found); add line_number "
            "from read_file to target one match, or set replace_all=true."
            + snippet_block
        )

    if fallback_spans:
        target = _stale_line_fallback(fallback_spans)
        if target is not None:
            return "stale_line", [target]

    if line_number is not None and any_candidates_found:
        raise ValueError(
            f"no match at line {line_number}; "
            f"matches found at lines {_format_candidate_lines(all_candidate_lines)}. "
            "Pass one of those line numbers, or reread the section."
        )

    base = (
        "old_string not found. The file's whitespace, casing, or punctuation "
        "may differ from what you sent."
    )
    closest = _format_closest_match_block(old_string, content)
    if closest:
        raise ValueError(
            base + " A near-match is shown below. If it is the intended target, retry "
            "with the actual text from the file. Otherwise reread the relevant section."
            + closest
        )
    raise ValueError(
        base + " No close match was found in the file; reread it with read_file to "
        "verify the exact text."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def replace(
    content: str,
    old_string: str,
    new_string: str,
    replace_all: bool = False,
    line_number: int | None = None,
    display_line_cap: int | None = None,
) -> str:
    """Replace old_string with new_string in content.

    Matching strategies (tried in order):
      1. Exact — str.find spans
      2. Line-trimmed — sliding window, comparing .strip() per line
      3. Unicode-normalized — strip + smart quotes/dashes/ellipsis → ASCII

    Parameters
    ----------
    line_number:
        Optional 1-based line number from read_file.  When old_string matches
        multiple times, only replace the match whose span includes this line.
        Ignored when replace_all is True or when the value is not a positive
        integer.
    display_line_cap:
        The length at which read_file and grep cut long lines. When set, a
        replacement whose last line segment is exactly the visible prefix of
        a longer line is refused, since the hidden rest of the line would
        silently survive the edit.

    Raises ValueError:
      - "old_string and new_string are identical ..." if old_string == new_string
      - "old_string not found ..." if no match in any pass
      - "multiple matches; add line_number ..." if >1 match and no line targeting
      - "no match at line N; matches found at lines ..." if line targeting misses
      - "multiple matches on line N; add more context ..." if line targeting is ambiguous
      - "old_string ends exactly at the N-character cutoff ..." if display_line_cap trips
    """
    if old_string == new_string:
        raise ValueError(
            "old_string and new_string are identical, so the edit would be a no-op"
        )

    if not old_string:
        raise ValueError("old_string must not be empty")

    if (
        isinstance(line_number, bool)
        or not isinstance(line_number, int)
        or line_number <= 0
    ):
        line_number = None

    if replace_all:
        line_number = None

    pass_name, spans = _select_spans(
        content, old_string, new_string, replace_all, line_number
    )
    if display_line_cap:
        for span in spans:
            line = _clipped_line_at(content, span, display_line_cap)
            if line is not None:
                raise ValueError(
                    f"old_string ends exactly at the {display_line_cap}-character "
                    f"cutoff that read_file and grep apply to line {line}, so the "
                    "hidden rest of that line would remain after new_string. End "
                    "old_string before the cutoff, or include the complete line, "
                    "which read_file and grep cannot display."
                )
    if replace_all and pass_name != "exact":
        return _replace_all_fuzzy(content, spans, new_string, old_string)
    return _apply_spans(content, spans, new_string, old_string)
