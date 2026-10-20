"""Strip quoted history from a plain-text Gmail body, keeping only the author's own words.

The backfill compares an agent draft with what the user really sent. A real reply
carries the whole earlier thread underneath it, so without this step every
comparison would be dominated by text the user did not write at that moment.
"""

from __future__ import annotations

import re

_ON_WROTE = re.compile(r"^On .{0,200} wrote:$")
_ORIGINAL = re.compile(r"^-{2,}\s*Original Message\s*-{2,}$", re.IGNORECASE)
_REACTION = "reacted via gmail"
# Gmail may wrap the attribution line; accept it split over up to this many lines.
_ON_WROTE_MAX_LINES = 3


def _is_attribution(lines: list[str], i: int) -> bool:
    """True when `lines[i]` starts an "On ... wrote:" line (possibly wrapped)."""
    if not lines[i].startswith("On "):
        return False
    joined = lines[i].strip()
    if _ON_WROTE.match(joined):
        return True
    for extra in lines[i + 1 : i + _ON_WROTE_MAX_LINES]:
        joined = f"{joined} {extra.strip()}"
        if _ON_WROTE.match(joined):
            return True
    return False


def _is_cut_line(lines: list[str], i: int) -> bool:
    line = lines[i]
    stripped = line.strip()
    return (
        _is_attribution(lines, i)
        or bool(_ORIGINAL.match(stripped))
        or _REACTION in line.lower()
        or line.rstrip() == "--"  # the "-- " signature delimiter, trailing space optional
    )


def strip_quoted(body: str) -> str:
    """The author's own text from a plain-text Gmail body.

    Removes, in one pass: everything from an `On ... wrote:` line (also when Gmail wraps
    it over two lines) to the end; everything from a `-----Original Message-----` line
    to the end; everything from Gmail's "reacted via Gmail" footer to the end; everything
    from a `-- ` signature delimiter to the end; and every line starting with `>`
    (quoted text, also when the author wrote their answer between the quoted lines).
    """
    lines = (body or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for i in range(len(lines)):
        if _is_cut_line(lines, i):
            lines = lines[:i]
            break
    kept = [line for line in lines if not line.lstrip().startswith(">")]
    return "\n".join(line.rstrip() for line in kept).strip()
