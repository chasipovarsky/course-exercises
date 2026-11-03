"""Grounded answer: Answer (Pydantic) via client.messages.parse(output_format=Answer), plus quote checks.

Signatures checked against the installed SDK (anthropic 2.4.0):
    Messages.parse(max_tokens, messages, model, ..., output_config, output_format, system, ...)
    ParsedMessage.parsed_output -> Answer | None; usage has input/output/cache_* token fields.
"""
from __future__ import annotations

import re
import time

from pydantic import BaseModel, Field

from context import Passage, render

ANSWER_MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6
EFFORT = "medium"

SYSTEM = """You answer questions about FastAPI using only the sources provided in the user message.
- Base every statement on the sources. Do not use outside knowledge.
- For each key statement add a citation: the source id (e.g. "S2") and a quote copied verbatim from that
  source - an exact, contiguous substring of its text, at most about 200 characters, no ellipses.
- If the sources do not contain the answer, set insufficient_context to true, say briefly that the
  documentation provided does not cover it, and return no citations."""


class Citation(BaseModel):
    source_id: str = Field(description="id of the source, e.g. S1")
    quote: str = Field(description="exact substring copied from that source")


class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    insufficient_context: bool


_client = None


def client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic()          # ANTHROPIC_API_KEY from the environment only
    return _client


def _norm(s: str) -> str:
    s = s.strip().strip('"“”\'`').strip()
    return re.sub(r"\s+", " ", s)


def verify_citations(ans: Answer, passages: list[Passage]) -> list[dict]:
    """Each quote must appear (whitespace-normalized) in the passage its id points to."""
    by_id = {p.id: _norm(p.text) for p in passages}
    out = []
    for c in ans.citations:
        src = by_id.get(c.source_id)
        q = _norm(c.quote)
        out.append({"source_id": c.source_id, "quote": c.quote,
                    "known_id": src is not None,
                    "verified": bool(src is not None and q and q in src)})
    return out


def cost_of(u) -> float:
    return (u.input_tokens * PRICE_IN + (u.cache_creation_input_tokens or 0) * PRICE_IN * 1.25
            + (u.cache_read_input_tokens or 0) * PRICE_IN * 0.1 + u.output_tokens * PRICE_OUT)


def ask(question: str, passages: list[Passage], *, system: str = SYSTEM, sources_text: str | None = None) -> dict:
    """Returns {answer, citations_check, all_verified, usd, seconds, usage, called_model}."""
    if not passages:
        ans = Answer(answer="The retrieved documentation does not contain an answer to this question.",
                     citations=[], insufficient_context=True)
        return {"answer": ans.model_dump(), "citations_check": [], "all_verified": None,
                "usd": 0.0, "seconds": 0.0, "usage": None, "called_model": False}
    sources_text = sources_text if sources_text is not None else render(passages)
    t0 = time.perf_counter()
    resp = client().messages.parse(
        model=ANSWER_MODEL,
        max_tokens=4096,
        output_config={"effort": EFFORT},
        system=system,
        messages=[{"role": "user", "content": f"<sources>\n{sources_text}\n</sources>\n\nQuestion: {question}"}],
        output_format=Answer,
    )
    secs = time.perf_counter() - t0
    ans = resp.parsed_output
    if ans is None:
        raise RuntimeError(f"no parsed output (stop_reason={resp.stop_reason})")
    checks = verify_citations(ans, passages)
    u = resp.usage
    return {"answer": ans.model_dump(), "citations_check": checks,
            "all_verified": all(c["verified"] for c in checks) if checks else None,
            "usd": round(cost_of(u), 7), "seconds": round(secs, 3),
            "usage": {"input": u.input_tokens, "output": u.output_tokens}, "called_model": True,
            "stop_reason": resp.stop_reason}
