"""Numeric guard: every number in an answer must appear in a chunk the answer cites."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .text import extract_numbers

CITE = re.compile(r"\[([A-Z0-9][A-Z0-9\-#.]*)\]")


@dataclass
class GuardResult:
    ok: bool
    offending: list[str] = field(default_factory=list)
    reason: str = ""


def cited_ids(answer: str) -> list[str]:
    return CITE.findall(answer)


def numeric_guard(answer: str, cited_texts: dict[str, str]) -> GuardResult:
    """Block the answer if it states a number that is not in any chunk it cites.

    cited_texts maps chunk/doc id -> text. Only ids actually cited in the answer count,
    so a number that sits in a retrieved-but-uncited chunk (Incident 1) is still blocked.
    """
    nums = extract_numbers(answer)
    if not nums:
        return GuardResult(True)
    ids = cited_ids(answer)
    if not ids:
        return GuardResult(False, [n.raw for n in nums], "numbers stated without any citation")
    allowed: set[float] = set()
    for cid in ids:
        if cid not in cited_texts:
            return GuardResult(False, [cid], f"citation {cid} is not a retrieved source")
        allowed |= {n.value for n in extract_numbers(cited_texts[cid])}
    bad = [n.raw for n in nums if n.value not in allowed]
    if bad:
        return GuardResult(False, bad, "number(s) not present in cited sources")
    return GuardResult(True)
