"""Bonus 2: question 12 split into one search per electric car, then the results are merged.

  python bonus_q12.py           # k=3 per sub-query, step-5 settings (headings, hybrid, current-only)
"""
import json
import sys
from pathlib import Path

from eval_retrieval import build_index, is_hit, reciprocal_rank
from rag.search import search

SUB_QUERIES = [
    "מה טווח הנסיעה של אופק E5 חשמלי (OF-E5)?",
    "מה טווח הנסיעה של אופק E7 חשמלי (OF-E7)?",
]


def merged_search(index, queries, k):
    """Runs each sub-query and merges the results: first hit of each query, then the second of each, and so on, without duplicates."""
    lists = [search(index, q, "hybrid", k, current_only=True) for q in queries]
    merged, seen = [], set()
    for rank in range(k):
        for found in lists:
            if rank < len(found) and found[rank].id not in seen:
                seen.add(found[rank].id)
                merged.append(found[rank])
    return lists, merged


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    q12 = next(q for q in json.loads(Path("golden.json").read_text(encoding="utf-8")) if q["id"] == 12)
    index = build_index("headings")

    single = search(index, q12["question"], "hybrid", k, current_only=True)
    print(f"\nsingle query (k={k}): {[c.id for c in single]}  hit={is_hit(q12, single)}")

    lists, merged = merged_search(index, SUB_QUERIES, k)
    for q, found in zip(SUB_QUERIES, lists):
        print(f"  sub-query: {q}\n    -> {[c.id for c in found]}")
    print(f"merged ({len(merged)} chunks): {[c.id for c in merged]}")
    print(f"hit={is_hit(q12, merged)}  rr={reciprocal_rank(q12, merged):.2f}")
    for needle in q12["answer_contains"]:
        where = [c.id for c in merged if needle in c.text]
        print(f"  {needle!r} found in {where}")


if __name__ == "__main__":
    main()
