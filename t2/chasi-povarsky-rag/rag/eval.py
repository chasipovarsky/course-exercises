"""Evaluation: recall@8, MRR (per question type), citation checks, latency and cost.

    python rag/eval.py --version v0 --out results/before.json
    python rag/eval.py --version v1 --out results/after.json
    python rag/eval.py --all-steps                   # every step to results/steps/<step>.json
    python rag/eval.py --calibrate                   # rerank score distribution -> min_score
    python rag/eval.py --version v0 --no-answer ...  # retrieval metrics only, no API calls

Hit rule: see "hit_rule" in golden.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean

from ingest import ROOT, load_corpus, sections
from search import STEPS, TOP_K, Embedder, Retriever

GOLDEN = ROOT / "golden.json"
RESULTS = ROOT / "results"
MIN_OVERLAP = 100
TYPES = ["identifier", "paraphrase", "multi_source", "no_answer"]


def gold_spans(golden: dict, docs) -> dict:
    """(file, heading) -> (start, end) in the expanded page; fails loudly if a heading is missing."""
    by_file = {d.file: d for d in docs}
    spans = {}
    for q in golden["questions"]:
        for group in q["sources"]:
            for s in group:
                secs = [x for x in sections(by_file[s["file"]]) if x.title == s["heading"]]
                if len(secs) != 1:
                    sys.exit(f"golden: {q['id']}: heading not found exactly once: {s}")
                spans[(s["file"], s["heading"])] = (secs[0].start, secs[0].end)
        for pat in q.get("verified_absent", []):
            n = sum(len(re.findall(pat, d.text, re.I)) for d in docs)
            if n:
                sys.exit(f"golden: {q['id']}: no_answer pattern {pat!r} found {n} times in the corpus")
    return spans


def is_hit(chunk, src: dict, spans: dict) -> bool:
    if chunk.file != src["file"]:
        return False
    s, e = spans[(src["file"], src["heading"])]
    overlap = min(e, chunk.end) - max(s, chunk.start)
    return overlap >= min(MIN_OVERLAP, e - s)


def score(q: dict, hits, spans: dict) -> dict:
    if q["type"] == "no_answer":
        return {"recall@8": None, "rr": None, "first_hit_rank": None, "hit_in_top8": None,
                "empty_retrieval": len(hits) == 0}
    group_hit = []
    first = None
    for g in q["sources"]:
        ranks = [h.rank for h in hits[:TOP_K] if any(is_hit(h.chunk, s, spans) for s in g)]
        group_hit.append(bool(ranks))
        if ranks:
            first = min(first or 10**9, min(ranks))
    return {"recall@8": sum(group_hit) / len(group_hit), "rr": 1.0 / first if first else 0.0,
            "first_hit_rank": first, "hit_in_top8": any(group_hit), "groups_hit": group_hit,
            "empty_retrieval": len(hits) == 0}


def summarize(records: list[dict]) -> dict:
    out = {}
    for t in TYPES:
        rs = [r for r in records if r["type"] == t]
        if not rs:
            continue
        if t == "no_answer":
            out[t] = {"n": len(rs),
                      "empty_retrieval": sum(r["metrics"]["empty_retrieval"] for r in rs),
                      "insufficient_context_true": sum(1 for r in rs if r.get("answer")
                                                       and r["answer"]["answer"]["insufficient_context"])
                      if all(r.get("answer") for r in rs) else None}
        else:
            out[t] = {"n": len(rs), "recall@8": round(mean(r["metrics"]["recall@8"] for r in rs), 4),
                      "mrr": round(mean(r["metrics"]["rr"] for r in rs), 4)}
    ans = [r for r in records if r["type"] != "no_answer"]
    out["answerable_mean"] = {"n": len(ans), "recall@8": round(mean(r["metrics"]["recall@8"] for r in ans), 4),
                              "mrr": round(mean(r["metrics"]["rr"] for r in ans), 4)}
    with_ans = [r for r in records if r.get("answer")]
    if with_ans:
        checks = [c for r in with_ans for c in r["answer"]["citations_check"]]
        out["answers"] = {
            "citations": len(checks), "citations_verified": sum(c["verified"] for c in checks),
            "answerable_marked_insufficient": sum(1 for r in with_ans if r["type"] != "no_answer"
                                                  and r["answer"]["answer"]["insufficient_context"]),
            "model_calls": sum(r["answer"]["called_model"] for r in with_ans),
            "answer_usd_total": round(sum(r["answer"]["usd"] for r in with_ans), 6),
        }
    out["latency"] = {"retrieval_s_mean": round(mean(r["retrieval_s"] for r in records), 4),
                      "answer_s_mean": round(mean(r["answer"]["seconds"] for r in with_ans), 3) if with_ans else None,
                      "total_s_mean": round(mean(r["retrieval_s"] + (r["answer"]["seconds"] if r.get("answer") else 0)
                                                 for r in records), 3)}
    return out


def run_step(step: str, retriever: Retriever, golden: dict, spans: dict, with_answers: bool) -> dict:
    from context import build_context, naive_context
    t0 = time.perf_counter()
    retriever.retrieve("warm up", step)                 # load models/index outside the timed loop
    load_s = time.perf_counter() - t0
    records = []
    for q in golden["questions"]:
        t = time.perf_counter()
        hits, trace = retriever.retrieve(q["question"], step)
        rs = time.perf_counter() - t
        if step == "v1":
            passages, ctx_stats = build_context(hits)
        else:
            passages, ctx_stats = naive_context(hits), {"in": len(hits), "out": len(hits)}
        rec = {"id": q["id"], "type": q["type"], "question": q["question"],
               "retrieved": [{"rank": h.rank, "chunk_id": h.chunk.id, "file": h.chunk.file,
                              "heading": " > ".join(h.chunk.heading_path), "score": round(h.score, 5),
                              **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in h.detail.items()},
                              "is_hit": any(is_hit(h.chunk, s, spans) for g in q["sources"] for s in g)}
                             for h in hits],
               "metrics": score(q, hits, spans), "trace": trace, "context": ctx_stats,
               "retrieval_s": round(rs, 4)}
        if with_answers:
            from answer import ask
            res = ask(q["question"], passages)
            res["passages"] = [{"id": p.id, "file": p.file, "chunk_ids": p.chunk_ids} for p in passages]
            rec["answer"] = res
        records.append(rec)
        m = rec["metrics"]
        a = rec.get("answer", {}).get("answer", {})
        print(f"  {q['id']:4} {q['type']:12} recall={m['recall@8']} first_hit={m['first_hit_rank']} "
              f"n={len(hits)} insufficient={a.get('insufficient_context')} "
              f"verified={rec.get('answer', {}).get('all_verified')}")
    manifest = json.loads((ROOT / "index" / "manifest.json").read_text(encoding="utf-8"))
    return {"step": step, "with_answers": with_answers, "model_load_s": round(load_s, 2),
            "index": manifest, "summary": summarize(records), "questions": records}


def calibrate(retriever: Retriever, golden: dict, spans: dict) -> dict:
    """Rerank score distribution on s4_rerank output and the chosen min_score."""
    rows = []
    for q in golden["questions"]:
        hits, _ = retriever.retrieve(q["question"], "s4_rerank")
        scores = [round(h.score, 4) for h in hits]
        if q["type"] == "no_answer":
            rows.append({"id": q["id"], "type": q["type"], "top8_scores": scores})
            continue
        best_per_group = []
        for g in q["sources"]:
            hs = [h.score for h in hits if any(is_hit(h.chunk, s, spans) for s in g)]
            best_per_group.append(round(max(hs), 4) if hs else None)
        rows.append({"id": q["id"], "type": q["type"], "top8_scores": scores,
                     "hit_scores": [round(h.score, 4) for h in hits if any(is_hit(h.chunk, s, spans)
                                                                         for g in q["sources"] for s in g)],
                     "best_hit_score_per_group": best_per_group})
    na_max = max(r["top8_scores"][0] for r in rows if r["type"] == "no_answer" and r["top8_scores"])
    keep = [s for r in rows if r["type"] != "no_answer" for s in r["best_hit_score_per_group"] if s is not None]
    upper = min(keep)
    if na_max < upper:
        thr, note = round((na_max + upper) / 2, 4), "separable: midpoint between max no_answer score and min needed hit score"
    else:
        thr, note = round(na_max + 1e-3, 4), "NOT separable: threshold just above max no_answer score; some hits are lost"
    return {"rule": "lower bound = max top-1 rerank score over no_answer questions; upper bound = the lowest "
                    "score among the best hit of each required source group (keeps every recall@8 hit). "
                    "min_score = midpoint if lower < upper.",
            "no_answer_max": na_max, "min_needed_hit_score": upper, "min_score": thr, "note": note,
            "all_answerable_top8_scores": sorted(s for r in rows if r["type"] != "no_answer" for s in r["top8_scores"]),
            "questions": rows,
            "caveat": "calibrated on the same 10 golden questions it is evaluated on -> optimistic"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=STEPS)
    ap.add_argument("--out")
    ap.add_argument("--all-steps", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-answer", action="store_true", help="skip the answer model (no API calls)")
    args = ap.parse_args()

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    spans = gold_spans(golden, load_corpus(ROOT / "corpus"))
    with_answers = not args.no_answer
    if with_answers and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set (needed for answers). Use --no-answer for retrieval only.")
    retriever = Retriever(Embedder())

    if args.calibrate:
        cal = calibrate(retriever, golden, spans)
        out = RESULTS / "steps" / "calibration.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cal, indent=2), encoding="utf-8")
        print(json.dumps({k: cal[k] for k in ("no_answer_max", "min_needed_hit_score", "min_score", "note")}, indent=2))
        return

    steps = STEPS if args.all_steps else [args.version]
    if not steps[0]:
        ap.error("give --version, --all-steps or --calibrate")
    for step in steps:
        print(f"[eval] {step}")
        res = run_step(step, retriever, golden, spans, with_answers)
        out = RESULTS / "steps" / f"{step}.json" if args.all_steps else Path(args.out or RESULTS / f"{step}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res["summary"], indent=2))
        print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
