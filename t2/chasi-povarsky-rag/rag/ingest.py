"""Ingest: load the FastAPI docs, expand code includes, chunk (v0 and v1), situate(), embed.

    python rag/ingest.py --corpus corpus/              # full build (situate() needs ANTHROPIC_API_KEY)
    python rag/ingest.py --corpus corpus/ --check-only # loader check only
    python rag/ingest.py --corpus corpus/ --no-situate # everything except situate()

Outputs go to index/ (git-ignored). situate() results are cached in cache/situate.jsonl,
keyed by sha256(document, chunk), so a rerun does not pay again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = ROOT / "index"
CACHE_DIR = ROOT / "cache"
SITUATE_CACHE = CACHE_DIR / "situate.jsonl"

SUBDIRS = ("tutorial", "advanced")
EXPECTED_FILES = 86

# v0: fixed windows of the e5 tokenizer
V0_WINDOW = 256
V0_OVERLAP = 32
# v1: structural chunks are packed up to this many e5 tokens (e5-small truncates at 512)
V1_MAX_TOKENS = 380

SITUATE_MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6          # $/token, Haiku 5.5, prompts <= 100K
CACHE_WRITE_MULT, CACHE_READ_MULT = 1.25, 0.10
CACHE_MIN_TOKENS = 512                                  # Haiku 5.5 minimum cacheable prefix
BUDGET_USD = 1.00

# {* ../../docs_src/x/tutorial001_py310.py hl[9] ln[3:7] title["app/main.py"] *}
INCLUDE_STAR = re.compile(r"^(?P<indent>[ \t]*)\{\*\s*(?P<path>\S+)(?P<opts>.*?)\*\}\s*$")
# {!> ../../docs_src/x.js!}  /  {!../../docs_src/x.html!}
INCLUDE_BANG = re.compile(r"^(?P<indent>[ \t]*)\{!>?\s*(?P<path>[^!\s]+)\s*!\}\s*$")
# anything that still looks like an include after expansion
LEFTOVER = re.compile(r"\{\*\s*\S*docs_src|\{!>?\s*\S*docs_src")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*(\{\s*#[^}]*\})?\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")
LANG = {".py": "python", ".js": "javascript", ".ts": "typescript", ".html": "html", ".css": "css",
        ".json": "json", ".sh": "bash", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml"}


@dataclass
class Doc:
    file: str            # e.g. "tutorial/query-params.md"
    title: str
    text: str            # Markdown with every include replaced by the referenced code
    includes: int = 0


@dataclass
class Section:
    level: int
    title: str
    path: list[str]      # heading breadcrumb, document title first
    start: int           # char offset of the heading line
    own_end: int         # next heading of any level
    end: int             # next heading of the same or a higher level (includes subsections)


@dataclass
class Chunk:
    id: str
    file: str
    start: int
    end: int
    text: str
    heading_path: list[str] = field(default_factory=list)
    context: str = ""


# ---------------------------------------------------------------- loader

def _parse_ranges(spec: str) -> list[tuple[int, int]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition(":")
        out.append((int(a), int(b or a)))
    return out


def _render_include(code_path: Path, opts: str) -> str:
    lines = code_path.read_text(encoding="utf-8").splitlines()
    m = re.search(r"\bln\[([^\]]*)\]", opts)
    if m:
        picked, prev_end = [], None
        for a, b in _parse_ranges(m.group(1)):
            if prev_end is not None and a > prev_end + 1:
                picked.append("# ... code omitted ...")
            picked.extend(lines[a - 1:b])
            prev_end = b
        lines = picked
    t = re.search(r'\btitle\["([^"]*)"\]', opts)
    if t:
        lines = [f"# {t.group(1)}"] + lines
    return "\n".join(lines).rstrip("\n")


def expand_includes(md: str, docs_en: Path) -> tuple[str, int]:
    """Replace each include line with the code it points to. Paths are relative to docs/en/."""
    out, in_fence, n = [], False, 0
    for line in md.splitlines():
        m = INCLUDE_STAR.match(line) or INCLUDE_BANG.match(line)
        if m:
            path = (docs_en / m.group("path")).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"include points to a missing file: {m.group('path')}")
            code = _render_include(path, m.groupdict().get("opts") or "")
            indent = m.group("indent")
            body = [indent + c if c else c for c in code.splitlines()]
            if in_fence:        # already inside a ``` block in the page: insert the raw code
                out.extend(body)
            else:
                out.append(f"{indent}```{LANG.get(path.suffix, '')}")
                out.extend(body)
                out.append(f"{indent}```")
            n += 1
            continue
        if FENCE.match(line):
            in_fence = not in_fence
        out.append(line)
    return "\n".join(out) + "\n", n


def load_corpus(corpus: Path) -> list[Doc]:
    docs_root = corpus / "fastapi" / "docs" / "en" / "docs"
    docs_en = docs_root.parent
    if not docs_root.is_dir():
        sys.exit(f"corpus not found at {docs_root}. Run: python corpus/download.py")
    docs = []
    for sub in SUBDIRS:
        for p in sorted((docs_root / sub).rglob("*.md")):
            text, n = expand_includes(p.read_text(encoding="utf-8"), docs_en)
            rel = p.relative_to(docs_root).as_posix()
            first = next((HEADING.match(l) for l in text.splitlines() if HEADING.match(l)), None)
            docs.append(Doc(rel, first.group(2) if first else rel, text, n))
    return docs


def check_loader(docs: list[Doc], expected: int, samples: int = 3) -> None:
    total = sum(d.includes for d in docs)
    leftover = [(d.file, i + 1, l) for d in docs for i, l in enumerate(d.text.splitlines()) if LEFTOVER.search(l)]
    print(f"[loader] files loaded: {len(docs)} (expected {expected})")
    print(f"[loader] include lines replaced: {total}")
    print(f"[loader] unreplaced include lines: {len(leftover)}")
    for f, ln, l in leftover[:10]:
        print(f"   {f}:{ln}: {l}")
    shown = 0
    for d in docs:
        if shown >= samples or not d.includes:
            continue
        lines = d.text.splitlines()
        idx = next(i for i, l in enumerate(lines) if l.strip().startswith("```python"))
        print(f"\n----- sample {shown + 1}: {d.file} (title: {d.title!r}, {d.includes} includes) -----")
        print("\n".join(lines[max(0, idx - 3): idx + 12]))
        shown += 1
    print()
    if leftover:
        sys.exit("[loader] FAILED: unreplaced includes remain")
    if len(docs) != expected:
        sys.exit(f"[loader] FAILED: expected {expected} files, got {len(docs)}")
    print("[loader] OK")


# ---------------------------------------------------------------- sections

def sections(doc: Doc) -> list[Section]:
    """Markdown headings outside code fences, with their spans in doc.text."""
    heads, pos, in_fence = [], 0, False
    for line in doc.text.splitlines(keepends=True):
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            m = HEADING.match(line.rstrip("\n"))
            if m:
                heads.append((len(m.group(1)), m.group(2).strip(), pos))
        pos += len(line)
    out, stack = [], []
    for i, (lvl, title, start) in enumerate(heads):
        own_end = heads[i + 1][2] if i + 1 < len(heads) else len(doc.text)
        end = next((h[2] for h in heads[i + 1:] if h[0] <= lvl), len(doc.text))
        stack = [s for s in stack if s[0] < lvl] + [(lvl, title)]
        out.append(Section(lvl, title, [t for _, t in stack], start, own_end, end))
    return out


# ---------------------------------------------------------------- tokenizer

_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
        _tok.model_max_length = 10**9       # only used for counting/offsets; the embedder truncates itself
    return _tok


def ntok(text: str) -> int:
    return len(tokenizer()(text, add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------- v0: fixed-size chunks

def chunk_v0(docs: list[Doc]) -> list[Chunk]:
    out = []
    for d in docs:
        enc = tokenizer()(d.text, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        step = V0_WINDOW - V0_OVERLAP
        for k, i in enumerate(range(0, max(len(offs), 1), step)):
            window = offs[i:i + V0_WINDOW]
            if not window:
                break
            s, e = window[0][0], window[-1][1]
            out.append(Chunk(f"v0:{d.file}#{k}", d.file, s, e, d.text[s:e]))
            if i + V0_WINDOW >= len(offs):
                break
    return out


# ---------------------------------------------------------------- v1: structural chunks

TOP_LEVEL_DEF = re.compile(r"^(@|def |async def |class )")


def _blocks(text: str, base: int) -> list[tuple[int, int, bool]]:
    """Split a section body into paragraphs and fenced code blocks: (start, end, is_code)."""
    blocks, pos, cur, in_fence, fence_start = [], 0, None, False, 0
    for line in text.splitlines(keepends=True):
        if FENCE.match(line):
            if not in_fence:
                if cur is not None:
                    blocks.append((cur, pos, False)); cur = None
                in_fence, fence_start = True, pos
            else:
                in_fence = False
                blocks.append((fence_start, pos + len(line), True))
        elif not in_fence:
            if line.strip():
                cur = pos if cur is None else cur
            elif cur is not None:
                blocks.append((cur, pos, False)); cur = None
        pos += len(line)
    if in_fence:
        blocks.append((fence_start, pos, True))
    elif cur is not None:
        blocks.append((cur, pos, False))
    return [(base + s, base + e, c) for s, e, c in blocks]


def _split_code(text: str, s: int, e: int) -> list[tuple[int, int]]:
    """Split a long code block at top-level def/class boundaries (decorators stay with their def)."""
    body = text[s:e]
    cuts, pos, prev_decorator = [], 0, False
    for line in body.splitlines(keepends=True):
        if TOP_LEVEL_DEF.match(line):
            if not prev_decorator and pos > 0:
                cuts.append(pos)
            prev_decorator = line.startswith("@")
        elif line.strip():
            prev_decorator = False
        pos += len(line)
    bounds = [0] + cuts + [len(body)]
    return [(s + a, s + b) for a, b in zip(bounds, bounds[1:]) if body[a:b].strip()]


def _split_long(text: str, s: int, e: int) -> list[tuple[int, int]]:
    """Fallback for a piece still over V1_MAX_TOKENS (tables, console output, import headers):
    pack whole lines; a single over-long line is cut by tokenizer offsets."""
    out, cur_s, cur_tok, pos = [], s, 0, s
    for line in text[s:e].splitlines(keepends=True):
        t = ntok(line)
        if t > V1_MAX_TOKENS:
            if pos > cur_s:
                out.append((cur_s, pos))
            offs = tokenizer()(line, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            for i in range(0, len(offs), V1_MAX_TOKENS):
                w = offs[i:i + V1_MAX_TOKENS]
                out.append((pos + w[0][0], pos + w[-1][1]))
            cur_s, cur_tok = pos + len(line), 0
        elif cur_tok + t > V1_MAX_TOKENS and pos > cur_s:
            out.append((cur_s, pos))
            cur_s, cur_tok = pos, t
        else:
            cur_tok += t
        pos += len(line)
    if pos > cur_s and text[cur_s:pos].strip():
        out.append((cur_s, pos))
    return out


def chunk_v1(docs: list[Doc]) -> list[Chunk]:
    out = []
    for d in docs:
        k = 0
        for sec in sections(d):
            pieces = []
            for s, e, is_code in _blocks(d.text[sec.start:sec.own_end], sec.start):
                if ntok(d.text[s:e]) <= V1_MAX_TOKENS:
                    pieces.append((s, e))
                    continue
                for a, b in (_split_code(d.text, s, e) if is_code else [(s, e)]):
                    pieces.extend([(a, b)] if ntok(d.text[a:b]) <= V1_MAX_TOKENS else _split_long(d.text, a, b))
            # drop the heading line itself; the breadcrumb carries it
            pieces = [(s, e) for s, e in pieces if not HEADING.match(d.text[s:e].strip())]
            # greedy packing of consecutive pieces up to V1_MAX_TOKENS
            groups, cur, cur_tok = [], [], 0
            for s, e in pieces:
                t = ntok(d.text[s:e])
                if cur and cur_tok + t > V1_MAX_TOKENS:
                    groups.append(cur); cur, cur_tok = [], 0
                cur.append((s, e)); cur_tok += t
            if cur:
                groups.append(cur)
            for g in groups:
                s, e = g[0][0], g[-1][1]
                out.append(Chunk(f"v1:{d.file}#{k}", d.file, s, e, d.text[s:e].strip("\n"), sec.path))
                k += 1
    return out


def v1_embed_text(c: Chunk, with_context: bool) -> str:
    crumb = " > ".join(c.heading_path)
    head = f"{c.context}\n" if with_context and c.context else ""
    return f"{head}{crumb}\n{c.text}"


# ---------------------------------------------------------------- situate()

SITUATE_PROMPT = (
    "Here is the chunk we want to situate within the whole document\n<chunk>\n{chunk}\n</chunk>\n"
    "Please give a short succinct context (50-100 tokens) to situate this chunk within the overall "
    "document for the purposes of improving search retrieval of the chunk. Mention the page topic and "
    "the specific FastAPI feature, class or parameter the chunk is about. "
    "Answer only with the succinct context and nothing else."
)


def situate_key(doc_text: str, chunk_text: str) -> str:
    return hashlib.sha256((doc_text + "\0" + chunk_text).encode("utf-8")).hexdigest()


def load_situate_cache() -> dict:
    cache = {}
    if SITUATE_CACHE.exists():
        for line in SITUATE_CACHE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r
    return cache


def estimate_situate_cost(docs: list[Doc], chunks: list[Chunk], cache: dict) -> dict:
    """Conservative estimate: Claude tokens ~ chars/3 (code-heavy text), ~400 output tokens per call
    (context + low-effort thinking). 'no_cache' assumes caching never kicks in."""
    by_file = {d.file: d for d in docs}
    todo = [c for c in chunks if situate_key(by_file[c.file].text, c.text) not in cache]
    per_doc: dict[str, list[Chunk]] = {}
    for c in todo:
        per_doc.setdefault(c.file, []).append(c)
    out_tok, prompt_tok = 400, 90
    cached = no_cache = 0.0
    for f, cs in per_doc.items():
        dt = len(by_file[f].text) / 3
        for i, c in enumerate(cs):
            ct = len(c.text) / 3 + prompt_tok
            full = (dt + ct) * PRICE_IN + out_tok * PRICE_OUT
            no_cache += full
            if dt < CACHE_MIN_TOKENS:
                cached += full
            else:
                mult = CACHE_WRITE_MULT if i == 0 else CACHE_READ_MULT
                cached += dt * mult * PRICE_IN + ct * PRICE_IN + out_tok * PRICE_OUT
    return {"calls": len(todo), "cached_already": len(chunks) - len(todo),
            "est_usd_with_cache": round(cached, 4), "est_usd_no_cache": round(no_cache, 4)}


def _cost(u) -> float:
    return (u.input_tokens * PRICE_IN + (u.cache_creation_input_tokens or 0) * PRICE_IN * CACHE_WRITE_MULT
            + (u.cache_read_input_tokens or 0) * PRICE_IN * CACHE_READ_MULT + u.output_tokens * PRICE_OUT)


def situate_all(docs: list[Doc], chunks: list[Chunk], workers: int = 6) -> dict:
    import anthropic
    client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY from the environment
    cache = load_situate_cache()
    by_file = {d.file: d for d in docs}
    lock = threading.Lock()
    stats = {"calls": 0, "usd": 0.0, "cache_read": 0, "cache_write": 0, "input": 0, "output": 0}
    CACHE_DIR.mkdir(exist_ok=True)

    def one(doc: Doc, c: Chunk) -> str:
        key = situate_key(doc.text, c.text)
        if key in cache:
            return cache[key]["context"]
        resp = client.messages.create(
            model=SITUATE_MODEL,
            max_tokens=1024,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": [
                {"type": "text", "text": f"<document>\n{doc.text}\n</document>",
                 "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": SITUATE_PROMPT.format(chunk=c.text)},
            ]}],
        )
        ctx = " ".join(b.text for b in resp.content if b.type == "text").strip()
        u = resp.usage
        rec = {"key": key, "file": c.file, "chunk": c.id, "context": ctx, "usd": _cost(u),
               "usage": {"input": u.input_tokens, "output": u.output_tokens,
                         "cache_read": u.cache_read_input_tokens or 0,
                         "cache_write": u.cache_creation_input_tokens or 0}}
        with lock:
            cache[key] = rec
            with SITUATE_CACHE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["calls"] += 1
            stats["usd"] += rec["usd"]
            for k in ("input", "output", "cache_read", "cache_write"):
                stats[k] += rec["usage"][k]
            if stats["calls"] % 50 == 0:
                print(f"  situate: {stats['calls']} calls, ${stats['usd']:.4f}")
        return ctx

    def per_doc(f: str):
        # sequential within a document so calls after the first read the cached document prefix
        for c in [c for c in chunks if c.file == f]:
            c.context = one(by_file[f], c)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(per_doc, sorted({c.file for c in chunks})))
    stats["seconds"] = round(time.time() - t0, 1)
    stats["usd"] = round(stats["usd"], 6)
    return stats


# ---------------------------------------------------------------- main

def save_chunks(name: str, chunks: list[Chunk]) -> None:
    (INDEX_DIR / f"{name}_chunks.json").write_text(
        json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=0), encoding="utf-8")


def load_chunks(name: str) -> list[Chunk]:
    return [Chunk(**c) for c in json.loads((INDEX_DIR / f"{name}_chunks.json").read_text(encoding="utf-8"))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="corpus/")
    ap.add_argument("--check-only", action="store_true", help="only run the loader check")
    ap.add_argument("--no-situate", action="store_true", help="skip situate() (no API calls)")
    ap.add_argument("--expect", type=int, default=EXPECTED_FILES)
    args = ap.parse_args()

    docs = load_corpus(Path(args.corpus))
    check_loader(docs, args.expect)
    if args.check_only:
        return

    from search import Embedder
    INDEX_DIR.mkdir(exist_ok=True)
    emb = Embedder()
    manifest = {"files": len(docs), "includes": sum(d.includes for d in docs)}
    commit = ROOT / "corpus" / "fastapi" / ".git"
    if commit.exists():
        import subprocess
        manifest["corpus_commit"] = subprocess.run(["git", "-C", str(commit.parent), "rev-parse", "HEAD"],
                                                   capture_output=True, text=True).stdout.strip()

    v0 = chunk_v0(docs)
    save_chunks("v0", v0)
    import numpy as np
    np.save(INDEX_DIR / "v0_emb.npy", emb.passages([c.text for c in v0]))
    manifest["v0_chunks"] = len(v0)
    print(f"[v0] {len(v0)} fixed-size chunks ({V0_WINDOW} tokens, overlap {V0_OVERLAP}) embedded")

    v1 = chunk_v1(docs)
    manifest["v1_chunks"] = len(v1)
    np.save(INDEX_DIR / "v1_emb_plain.npy", emb.passages([v1_embed_text(c, False) for c in v1]))
    print(f"[v1] {len(v1)} structural chunks embedded (no context)")

    cache = load_situate_cache()
    est = estimate_situate_cost(docs, v1, cache)
    print(f"[situate] estimate: {est}")
    manifest["situate_estimate"] = est
    if args.no_situate:
        print("[situate] skipped (--no-situate)")
    elif est["calls"] and not os.environ.get("ANTHROPIC_API_KEY"):
        print("[situate] skipped: ANTHROPIC_API_KEY is not set")
    elif est["est_usd_no_cache"] > BUDGET_USD:
        sys.exit(f"[situate] STOP: estimate ${est['est_usd_no_cache']} exceeds ${BUDGET_USD}. Ask before running.")
    else:
        stats = situate_all(docs, v1)
        manifest["situate_run"] = stats
        print(f"[situate] done: {stats}")
    # attach whatever contexts are cached (all of them after a full run)
    by_file = {d.file: d for d in docs}
    cache = load_situate_cache()
    for c in v1:
        r = cache.get(situate_key(by_file[c.file].text, c.text))
        c.context = r["context"] if r else ""
    have = sum(1 for c in v1 if c.context)
    manifest["v1_with_context"] = have
    # guard.py shares the cache file; its injected page is not part of the corpus cost
    manifest["situate_total_usd_all_runs"] = round(sum(r["usd"] for r in cache.values()
                                                       if not r["file"].startswith("injected/")), 6)
    save_chunks("v1", v1)
    if have == len(v1):
        np.save(INDEX_DIR / "v1_emb_ctx.npy", emb.passages([v1_embed_text(c, True) for c in v1]))
        print(f"[v1] {len(v1)} chunks embedded with context")
    else:
        print(f"[v1] only {have}/{len(v1)} chunks have context; v1_emb_ctx.npy not built")
    (INDEX_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] {json.dumps(manifest)}")


if __name__ == "__main__":
    main()
