"""ReliTextLoc's OneToOne selector operating on the native top five cells."""

from __future__ import annotations

import math
from typing import Sequence

from relitextloc.parsing import parse_simple_text

ALLOWED = frozenset(("rank", "cell_id", "native_score"))


def _select(candidates: Sequence[dict], scores: Sequence[float]) -> tuple[dict, bool, bool]:
    pairs = sorted(zip(candidates, scores), key=lambda item: (int(item[0]["rank"]), str(item[0]["cell_id"])))
    best = max(float(score) for _, score in pairs)
    tied = [row for row, score in pairs if float(score) == best]
    return min(tied, key=lambda row: (int(row["rank"]), str(row["cell_id"]))), len(tied) > 1, len(set(float(x) for x in scores)) == 1

def maximum_matching_edges(edges: Sequence[Sequence[int]]) -> int:
    """Original augmenting-path loop; synthetic graphs can test reassignment."""
    matched: dict[int, int] = {}

    def augment(hidx: int, seen: set[int]) -> bool:
        for oidx in edges[hidx]:
            if oidx in seen:
                continue
            seen.add(oidx)
            if oidx not in matched or augment(matched[oidx], seen):
                matched[oidx] = hidx
                return True
        return False

    result = 0
    for hidx in range(len(edges)):
        result += int(augment(hidx, set()))
    return result

def _maximum_matching(hints, objects: Sequence[dict]) -> int:
    edges = []
    for hint in hints:
        if not hint.parsed:
            edges.append([])
        else:
            edges.append([i for i, obj in enumerate(objects) if obj["label"] == hint.label and obj["color"] == hint.color])
    return maximum_matching_edges(edges)

def _safe_candidates(candidates):
    if len(candidates) != 5:
        raise ValueError("selector requires exactly Top-5")
    rows = []
    for row in candidates:
        if set(row) != ALLOWED:
            raise ValueError("candidate boundary violation")
        rows.append({"rank": int(row["rank"]), "cell_id": str(row["cell_id"]), "native_score": float(row["native_score"])})
    rows.sort(key=lambda x: (x["rank"], x["cell_id"]))
    if [x["rank"] for x in rows] != [1, 2, 3, 4, 5]:
        raise ValueError("ranks must be 1..5")
    if len({row["cell_id"] for row in rows}) != 5:
        raise ValueError("Top-5 cell IDs must be unique")
    if not all(math.isfinite(row["native_score"]) for row in rows):
        raise ValueError("Native scores must be finite")
    return rows

def one_to_one_select(text, candidates, map_objects):
    rows = _safe_candidates(candidates)
    hints = parse_simple_text(text)
    counts = [_maximum_matching(hints, map_objects[row["cell_id"]]) for row in rows]
    scores = [count / len(hints) if hints else 0.0 for count in counts]
    chosen, tied, equal = _select(rows, scores)
    parsed = sum(h.parsed for h in hints)
    return {
        "selected_cell_id": chosen["cell_id"], "selected_rank": chosen["rank"],
        "support_counts": counts, "scores": scores,
        "parsed_hints": parsed, "total_hints": len(hints),
        "parse_status": "full" if hints and parsed == len(hints) else "partial" if parsed else "failed",
        "fallback_to_native": parsed == 0, "tie_for_best": tied, "all_scores_equal": equal,
    }
