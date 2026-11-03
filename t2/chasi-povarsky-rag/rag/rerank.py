"""Rerank: cross-encoder scoring of (query, chunk) pairs, and the min_score threshold.

Scores are the raw logits of cross-encoder/ms-marco-MiniLM-L-6-v2 (no sigmoid), so they are not
bounded to [0, 1]. MIN_SCORE is calibrated by `python rag/eval.py --calibrate` on the same 10 golden
questions (see results/steps/calibration.json), so it is likely optimistic.
"""
from __future__ import annotations

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# set from results/steps/calibration.json
MIN_SCORE = None


class Reranker:
    def __init__(self, name: str = RERANK_MODEL):
        import torch
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name, max_length=512, activation_fn=torch.nn.Identity())

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=32,
                                                      show_progress_bar=False)]


def apply_threshold(scored: list[tuple[object, float]], min_score: float) -> list[tuple[object, float]]:
    return [(x, s) for x, s in scored if s >= min_score]
