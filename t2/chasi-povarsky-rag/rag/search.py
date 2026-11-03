"""Search: e5 embeddings, vector search, BM25, reciprocal rank fusion, and the retrieval pipelines.

Pipelines (each is one measured step, see eval.py):
    v0            fixed-size chunks, vector only, top-8, no threshold   (retrieve_v0)
    s1_structure  structural chunks (headings / functions), vector only, top-8
    s2_situate    + situate() context in the embedded text
    s3_hybrid     + BM25 (with context), 75 from each, RRF k=60, top-8
    s4_rerank     + cross-encoder rerank of up to 100 fused candidates, top-8
    s5_threshold  + min_score threshold                                  (retrieve_v1)
    v1            same retrieval as s5_threshold; answers use build_context() instead of naive_context()
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ingest import INDEX_DIR, Chunk, load_chunks, v1_embed_text

E5 = "intfloat/multilingual-e5-small"
TOP_K = 8
HYBRID_EACH = 75
RRF_K = 60
RERANK_MAX = 100

STEPS = ["v0", "s1_structure", "s2_situate", "s3_hybrid", "s4_rerank", "s5_threshold", "v1"]


class Embedder:
    def __init__(self, name: str = E5):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([f"passage: {t}" for t in texts], batch_size=32, normalize_embeddings=True,
                                 show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

    def query(self, text: str) -> np.ndarray:
        return self.model.encode([f"query: {text}"], normalize_embeddings=True, convert_to_numpy=True)[0]


def vector_search(qvec: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    scores = matrix @ qvec                       # cosine: both sides are normalized
    idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in idx]


_TOKEN = re.compile(r"[a-z_][a-z0-9_]*|\d+")


def bm25_tokens(text: str) -> list[str]:
    """Lowercased identifiers/words; snake_case names also contribute their parts."""
    out = []
    for t in _TOKEN.findall(text.lower()):
        out.append(t)
        if "_" in t.strip("_"):
            out.extend(p for p in t.split("_") if p)
    return out


class BM25:
    def __init__(self, texts: list[str]):
        from rank_bm25 import BM25Okapi
        self.bm = BM25Okapi([bm25_tokens(t) for t in texts])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm.get_scores(bm25_tokens(query))
        idx = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for r, doc in enumerate(ranking, start=1):
            fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + r)
    return sorted(fused.items(), key=lambda x: -x[1])


@dataclass
class Hit:
    chunk: Chunk
    rank: int
    score: float
    detail: dict


class Retriever:
    """Loads the index once and runs any of the STEPS pipelines."""

    def __init__(self, embedder: Embedder | None = None):
        self.emb = embedder or Embedder()
        self._cache: dict = {}

    def _get(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    def v0(self):
        return self._get("v0", lambda: (load_chunks("v0"), np.load(INDEX_DIR / "v0_emb.npy")))

    def v1(self, with_context: bool):
        chunks = self._get("v1_chunks", lambda: load_chunks("v1"))
        name = "v1_emb_ctx.npy" if with_context else "v1_emb_plain.npy"
        return chunks, self._get(name, lambda: np.load(INDEX_DIR / name))

    def bm25(self):
        chunks = self._get("v1_chunks", lambda: load_chunks("v1"))
        return self._get("bm25", lambda: BM25([v1_embed_text(c, True) for c in chunks]))

    def reranker(self):
        from rerank import Reranker
        return self._get("reranker", Reranker)

    def retrieve(self, query: str, step: str, min_score: float | None = None) -> tuple[list[Hit], dict]:
        """Returns (hits, trace). trace records candidate counts and rerank scores for analysis."""
        trace: dict = {"step": step}
        qv = self.emb.query(query)
        if step == "v0":
            chunks, mat = self.v0()
            res = vector_search(qv, mat, TOP_K)
            return [Hit(chunks[i], r, s, {"cos": s}) for r, (i, s) in enumerate(res, 1)], trace
        chunks, mat = self.v1(with_context=step != "s1_structure")
        if step in ("s1_structure", "s2_situate"):
            res = vector_search(qv, mat, TOP_K)
            return [Hit(chunks[i], r, s, {"cos": s}) for r, (i, s) in enumerate(res, 1)], trace

        vec = vector_search(qv, mat, HYBRID_EACH)
        lex = self.bm25().search(query, HYBRID_EACH)
        fused = rrf([[i for i, _ in vec], [i for i, _ in lex]])
        vr = {i: r for r, (i, _) in enumerate(vec, 1)}
        lr = {i: r for r, (i, _) in enumerate(lex, 1)}
        trace.update(vector_candidates=len(vec), bm25_candidates=len(lex), fused_candidates=len(fused))

        def detail(i):
            return {"vec_rank": vr.get(i), "bm25_rank": lr.get(i)}

        if step == "s3_hybrid":
            return [Hit(chunks[i], r, s, {"rrf": s, **detail(i)}) for r, (i, s) in enumerate(fused[:TOP_K], 1)], trace

        cands = fused[:RERANK_MAX]
        trace["rerank_in"] = len(cands)
        scored = self.reranker().score(query, [v1_embed_text(chunks[i], True) for i, _ in cands])
        order = sorted(zip([i for i, _ in cands], scored, [s for _, s in cands]), key=lambda x: -x[1])
        top = order[:TOP_K]
        trace["rerank_top8_scores"] = [round(float(s), 4) for _, s, _ in top]
        if step in ("s5_threshold", "v1"):
            from rerank import MIN_SCORE, apply_threshold
            thr = MIN_SCORE if min_score is None else min_score
            if thr is None:
                raise RuntimeError("rerank.MIN_SCORE is not calibrated yet: run python rag/eval.py --calibrate")
            trace["min_score"] = thr
            top = [(i, s, f) for (i, f), s in apply_threshold([((i, f), s) for i, s, f in top], thr)]
        return [Hit(chunks[i], r, float(s), {"rerank": float(s), "rrf": f, **detail(i)})
                for r, (i, s, f) in enumerate(top, 1)], trace


def retrieve_v0(retriever: Retriever, query: str) -> list[Hit]:
    return retriever.retrieve(query, "v0")[0]


def retrieve_v1(retriever: Retriever, query: str) -> list[Hit]:
    return retriever.retrieve(query, "v1")[0]
