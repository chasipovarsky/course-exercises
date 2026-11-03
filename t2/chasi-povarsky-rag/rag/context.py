"""Context assembly for the answer model.

naive_context()  v0: the retrieved chunks as-is, in rank order, ids S1..Sn. No dedup, no budget.
build_context()  v1: merges duplicates (same chunk, or overlapping/adjacent spans of the same page),
                 keeps a token budget, orders passages (pages by best rank, document order inside a
                 page) and gives each passage an id.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CONTEXT_BUDGET_TOKENS = 3000


def approx_tokens(text: str) -> int:
    # Claude tokens for English prose + code run roughly 3.5 chars/token; slightly conservative
    return int(len(text) / 3.5) + 1


@dataclass
class Passage:
    id: str
    file: str
    heading: str
    text: str
    chunk_ids: list[str] = field(default_factory=list)
    best_rank: int = 0
    start: int = 0
    end: int = 0


def naive_context(hits) -> list[Passage]:
    return [Passage(f"S{n}", h.chunk.file, " > ".join(h.chunk.heading_path), h.chunk.text, [h.chunk.id],
                    h.rank, h.chunk.start, h.chunk.end) for n, h in enumerate(hits, 1)]


def build_context(hits, budget_tokens: int = CONTEXT_BUDGET_TOKENS) -> tuple[list[Passage], dict]:
    stats = {"in": len(hits), "duplicates_merged": 0, "dropped_for_budget": 0}
    groups: list[dict] = []
    for h in sorted(hits, key=lambda h: h.rank):
        c = h.chunk
        g = next((g for g in groups if g["file"] == c.file and c.start <= g["end"] and c.end >= g["start"]), None)
        if g:                                    # same chunk or overlapping/adjacent span: merge
            stats["duplicates_merged"] += 1
            g["members"].append(h)
            g["start"], g["end"] = min(g["start"], c.start), max(g["end"], c.end)
        else:
            groups.append({"file": c.file, "start": c.start, "end": c.end, "members": [h], "best": h.rank})

    kept, used = [], 0
    for g in sorted(groups, key=lambda g: g["best"]):           # spend the budget in relevance order
        members = sorted(g["members"], key=lambda h: h.chunk.start)
        text = _merge_text(members)
        cost = approx_tokens(text)
        if kept and used + cost > budget_tokens:
            stats["dropped_for_budget"] += len(members)
            continue
        used += cost
        crumb = members[0].chunk.heading_path
        kept.append(Passage("", g["file"], " > ".join(crumb), text, [m.chunk.id for m in members],
                            g["best"], g["start"], g["end"]))

    page_rank = {}
    for p in kept:
        page_rank[p.file] = min(page_rank.get(p.file, 10**9), p.best_rank)
    kept.sort(key=lambda p: (page_rank[p.file], p.start))       # present pages by relevance, text in order
    for n, p in enumerate(kept, 1):
        p.id = f"S{n}"
    stats.update(out=len(kept), tokens=used)
    return kept, stats


def _merge_text(members) -> str:
    """Join chunks of one page in document order, dropping the overlapping part of each next chunk."""
    out, end = members[0].chunk.text, members[0].chunk.end
    for m in members[1:]:
        c = m.chunk
        if c.end <= end:
            continue
        if c.start >= end:
            out += "\n\n" + c.text
        else:
            cut = end - c.start
            out += c.text[cut:] if len(c.text) > cut else ""
        end = c.end
    return out


def render(passages: list[Passage]) -> str:
    return "\n\n".join(f'<source id="{p.id}" page="{p.file}" section="{p.heading}">\n{p.text}\n</source>'
                       for p in passages)
