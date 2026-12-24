from __future__ import annotations

import re
from dataclasses import dataclass, field

_BLOCK = re.compile(r"^<{5,9} ?SEARCH[ \t]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} ?REPLACE[ \t]*$", re.S | re.M)


@dataclass
class PatchResult:
    code: str | None
    applied: int = 0
    skipped: list[str] = field(default_factory=list)
    full: bool = False


def blocks(reply: str) -> list[tuple[str, str]]:
    return [(s, r) for s, r in _BLOCK.findall(reply or "")]


def _rstrip_lines(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.split("\n"))


def _replace_once(code: str, search: str, replace: str) -> tuple[str | None, str]:
    if not search.strip():
        return None, "empty SEARCH"
    n = code.count(search)
    if n == 1:
        return code.replace(search, replace, 1), ""
    if n > 1:
        return None, f"SEARCH found {n} times"
    lines, want = code.split("\n"), _rstrip_lines(search).rstrip("\n").split("\n")
    stripped = [line.rstrip() for line in lines]
    hits = [i for i in range(len(lines) - len(want) + 1) if stripped[i:i + len(want)] == want]
    if len(hits) != 1:
        return None, "SEARCH not found" if not hits else f"SEARCH found {len(hits)} times (ignoring trailing spaces)"
    i = hits[0]
    new = replace.rstrip("\n").split("\n") if replace.strip() else []
    return "\n".join(lines[:i] + new + lines[i + len(want):]), ""


def apply(code: str, reply: str, extract_full) -> PatchResult:
    found = blocks(reply)
    if not found:
        full = extract_full(reply)
        return PatchResult(code=full, full=full is not None, skipped=[] if full else ["no blocks and no module"])
    out, result = code, PatchResult(code=None)
    for search, replace in found:
        new, why = _replace_once(out, search, replace)
        if new is None:
            result.skipped.append(why)
        else:
            out, result.applied = new, result.applied + 1
    if result.applied:
        result.code = out
    return result


_RANGE = re.compile(r"^<{5,9} ?LINES (\d+)(?: ?- ?(\d+))?[ \t]*\n(.*?)^={5,9}[ \t]*\n(.*?)^>{5,9} ?REPLACE[ \t]*$", re.S | re.M)
_NUMBER = re.compile(r"^ *\d+\| ?")
NEAR = 8


def numbered(code: str) -> str:
    return "\n".join(f"{number}|{line}" for number, line in enumerate(code.split("\n"), 1))


def _locate(lines: list[str], number: int, start: str) -> int | None:
    """Index of the line the edit means: the one with its number, else the nearest one close by that starts as quoted."""
    want = _NUMBER.sub("", start).strip()
    if not want:
        return number - 1 if 1 <= number <= len(lines) and not lines[number - 1].strip() else None
    for step in range(NEAR + 1):
        hits = [i for i in {number - 1 - step, number - 1 + step} if 0 <= i < len(lines) and lines[i].strip().startswith(want)]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def finished_lines(reply: str) -> int:
    """How many complete line edits a reply holds, also when it stops in the middle of the next one."""
    return len(_RANGE.findall(reply or ""))


def apply_lines(code: str, reply: str, extract_full) -> PatchResult:
    """Edits given as line ranges of `code`. All numbers refer to `code` as it was sent. A reply without any goes to apply."""
    found = _RANGE.findall(reply or "")
    if not found:
        return apply(code, reply, extract_full)
    lines, result, spans = code.split("\n"), PatchResult(code=None), []
    for first, last, quoted, replacement in found:
        quotes = quoted.rstrip("\n").split("\n")
        start = _locate(lines, int(first), quotes[0])
        stop = start if not last or last == first else _locate(lines, int(last), quotes[-1]) if len(quotes) > 1 else None
        if start is None or stop is None or stop < start:
            result.skipped.append(f"lines {first}-{last or first} do not match")
        elif any(start <= b and a <= stop for a, b, _ in spans):
            result.skipped.append(f"lines {first}-{last or first} overlap another edit")
        else:
            new = replacement[:-1].split("\n") if replacement.strip() else []
            if new and all(_NUMBER.match(line) for line in new if line.strip()):
                new = [_NUMBER.sub("", line, count=1) for line in new]
            spans.append((start, stop, new))
    for start, stop, new in sorted(spans, key=lambda span: span[0], reverse=True):
        lines[start:stop + 1] = new
    result.applied = len(spans)
    if spans:
        result.code = "\n".join(lines)
    return result
