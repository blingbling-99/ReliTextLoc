"""Frozen Simple-template parser, extracted from the P1-A core.

Exact sentence splitting, case, colors, punctuation and failed slots are retained.
The historical LEGAL_COLORS constant is informational, not a validation filter.
See manifests/selector_sources.json for the original file identities.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

DIRECTIONS = ("north", "south", "east", "west", "on-top")

CLASSES = (
    "box", "bridge", "building", "fence", "garage", "guard rail", "lamp",
    "parking", "pole", "road", "sidewalk", "smallpole", "stop", "terrain",
    "traffic light", "traffic sign", "trash bin", "tunnel", "vegetation",
    "vending machine", "wall", "dynamic", "ground", "static", "water", "stairs",
)

LEGAL_COLORS = ("dark-green", "gray", "gray-green", "bright-gray", "black", "green", "beige")

_CLASS_PATTERN = "|".join(re.escape(x) for x in sorted(CLASSES, key=len, reverse=True))

_HINT_RE = re.compile(
    rf"^The pose is (?P<direction>{'|'.join(map(re.escape, DIRECTIONS))}) "
    rf"of a (?P<color>.+?) (?P<label>{_CLASS_PATTERN})\.$"
)

@dataclass(frozen=True)
class Hint:
    raw: str
    parsed: bool
    direction: str | None = None
    color: str | None = None
    label: str | None = None

def parse_simple_text(text: str) -> list[Hint]:
    """Parse every public Simple-template sentence, preserving failed hints."""
    text = text.strip()
    if not text:
        return []
    parts = text[:-1].split(". ") if text.endswith(".") else text.split(". ")
    raw_hints = [part + "." for part in parts if part]
    out: list[Hint] = []
    for raw in raw_hints:
        match = _HINT_RE.fullmatch(raw)
        if match is None:
            out.append(Hint(raw=raw, parsed=False))
        else:
            values = match.groupdict()
            out.append(Hint(raw=raw, parsed=True, **values))
    return out
