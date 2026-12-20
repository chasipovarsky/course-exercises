"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import os
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


# ---- router rules --------------------------------------------------------------------------------------------
# Measured in step 3a (python compare_configs.py cached haiku opus): Haiku is as good as Sonnet on most questions,
# at about a twentieth of the price, and fails in two general situations:
#   1. a price question: the company has an old price list that was superseded, and Haiku half the time ignores the
#      "only current documents" rule and quotes the old price next to the new one;
#   2. a question with several parts: Haiku ignores "answer every part" and answers as if there were one part.
# So: those two shapes go to Sonnet, everything else to Haiku. Opus is not used (step 3a: same quality as Sonnet,
# twice the price, p95 over budget).
# The rules read only the question's text: general words and punctuation. No model names, no product names, nothing
# taken from a specific task: in production the questions are new.

# Rule 1, price/cost words. Prices are what changes from year to year, so a price question is the most likely to meet
# a superseded document. Bare "כמה" is deliberately NOT here: it also opens "כל כמה זמן" / "כמה ק״מ", which are not
# prices; a price question with "כמה" almost always says "כמה עולה", and "עולה" is in the list.
PRICE = re.compile(r"מחיר|מחירון|עולה|עולות|עלות|לעלות|בכמה|תשלום|₪|ש״ח|ש\"ח|שקל")

# Rule 2, several parts. Each pattern is a general way Hebrew joins two questions into one:
MULTI_PART = [
    # two or more question marks: two questions in one message
    (re.compile(r"\?.*\?", re.S), "several question marks"),
    # "בין X ל־Y": a comparison needs facts about two things (two searches, two answers)
    (re.compile(r"(^|\s)בין\s.+\sל\S"), "בין ... ל..."),
    # "X לעומת Y": a comparison, the same as above
    (re.compile(r"לעומת"), "לעומת"),
    # "וגם": an explicit second request
    (re.compile(r"(^|\s)וגם(\s|$)"), "וגם"),
    # vav + a question word ("ומה", "ולכמה", "ואיך"...): a second question joined to the first
    (re.compile(r"(^|[\s,])ו(מה|כמה|לכמה|בכמה|איך|מתי|האם|אילו|איזה|איזו|מי|למה|היכן|איפה)(\s|$)"), "ו + question word"),
    # two or more commas: a list of items, each one a part to answer
    (re.compile(r",.*,", re.S), "a list (two or more commas)"),
]


# Experiment variant (routed-years), chosen with the environment variable ROUTER_VARIANT=years; without it the router
# is exactly the main one above. In it, "בין X ל־Y" goes to Sonnet only when the question has a year (4 digits):
# a comparison between two periods must quote the old, superseded document on purpose, which is where Haiku is
# unsteady (step 3b experiment: c01 passed in only 2 of 3 trials on Haiku). A comparison of two things in the present
# ("בין X ל־Y" without a year) is one Haiku handles as well as Sonnet (comparison category, step 3a).
# agent.py calls route(question) without the configuration's name, hence an environment variable.
YEAR = re.compile(r"(?<!\d)\d{4}(?!\d)")          # exactly 4 digits: 2023, 2025 (not 179,900, not 10%)
BETWEEN_RULE = MULTI_PART[1][1]


def route_with_reason(question: str) -> tuple[str, str]:
    """The model for this question and the rule that chose it (for the notes and the report)."""
    years_variant = os.environ.get("ROUTER_VARIANT", "") == "years"
    for pattern, why in MULTI_PART:
        if pattern.search(question):
            if years_variant and why == BETWEEN_RULE:
                if not YEAR.search(question):
                    continue                       # a present-day comparison: the other rules decide
                return SONNET, f"multi-part: {why} with a year"
            return SONNET, f"multi-part: {why}"
    m = PRICE.search(question)
    if m:
        return SONNET, f"price: '{m.group(0)}'"
    return HAIKU, "default: a single, non-price question"


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Decided from the question's text alone (rules above); never from the dataset's metadata."""
    return route_with_reason(question)[0]


# ---- cascade checks ------------------------------------------------------------------------------------------
# Haiku answers first; these checks decide whether to pay for a second run on Sonnet. They are code only: no extra
# model call, and they read only what the run recorded (report, citations, fetched) and the documents' own status
# (which the fetch tool returns to the agent), never the expected answer. Each escalation pays twice (money and time),
# so every check targets a failure seen in step 3a, not "anything that looks a little odd".
CLAIM = re.compile(r"\[\d+\]")                                  # a sentence that carries a citation
HEDGE = re.compile(r"ייתכן|כנראה|לא בטוח|אולי|בערך|משוער")       # the model guessing instead of quoting
# A standalone number (204, 2,500, 179,900), not digits inside a word: "OF-450" and "E5" are names, not values.
NUMBER = re.compile(r"(?<![\w\-])\d[\d,.]*")
MIN_REPORT_CHARS = 15     # below this there is no sentence at all; a short answer WITH a citation is a valid answer


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration. The first check that fires wins."""
    question, report = result.get("question", ""), (result.get("report") or "").strip()
    citations, fetched = result.get("citations", []), set(result.get("fetched", []))
    body = report.partition("מקורות:")[0]
    sentences = [s for s in body.splitlines() if s.strip()]
    claims = [s for s in sentences if CLAIM.search(s)]
    abstained = GAP in report                    # "לא מצאתי מקור רשמי": a legitimate answer when there is no source

    # 1. Empty or almost empty answer: nothing to show the manager. Never a valid result. (Length alone is not a
    #    problem: "the power is 204 hp [1]" is a complete answer. Only an answer too short to hold a sentence.)
    if len(body) < MIN_REPORT_CHARS and not claims:
        return True, "empty or too short"

    # 2. Claims without sources: no citation at all, and the model did not say it found nothing. An answer that
    #    abstains ("לא מצאתי מקור רשמי") is NOT escalated: on questions with no source it is the right answer, and
    #    Sonnet would only pay to say the same thing (no_source: same pass rate on both models in step 3a).
    if not citations and not abstained:
        return True, "no citations and no 'not found'"

    # 3. A cited source that was never opened: an invented citation (the gate tolerates ~0 of these).
    unopened = [c["doc_id"] for c in citations if c["doc_id"] not in fetched]
    if unopened:
        return True, f"cites a document it never opened: {', '.join(unopened)}"

    # 4. A cited document that was superseded, when the question names no year. Step 3a: half the time Haiku ignores
    #    "only current documents" and quotes the old price list. With a year in the question, quoting the old
    #    document can be exactly what was asked ("what changed between 2023 and 2025").
    docs = corpus().docs
    stale = [c["doc_id"] for c in citations if c["doc_id"] in docs and docs[c["doc_id"]].status == "superseded"]
    if stale and not YEAR.search(question):
        return True, f"cites a superseded document: {', '.join(stale)}"

    # 5. Two claims that say the same thing with different numbers: e.g. an old and a new price side by side. Found
    #    by comparing the sentences with their numbers and citations removed.
    seen: dict[str, set] = {}
    for s in claims:
        key = NUMBER.sub("#", CLAIM.sub("", s)).strip()
        nums = frozenset(NUMBER.findall(CLAIM.sub("", s)))
        if nums and key in seen and nums not in seen[key]:
            return True, "the same claim with two different numbers"
        seen.setdefault(key, set()).add(nums)

    # 6. A multi-part question answered with fewer claims than it has parts (abstentions count as an answer to a
    #    part). Step 3a: Haiku answers a multi-part question as if it had one part.
    parts = split_parts(question)
    answered = len(claims) + report.count(GAP)
    if len(parts) > 1 and answered < len(parts):
        return True, f"{len(parts)}-part question, {answered} answered"

    # 7. Hedging words in the model's OWN words: a sentence without a citation that guesses. A cited sentence quotes
    #    its source, and a source may itself say "ייתכן" (a recall notice: "it may be that the cap is loose").
    for s in sentences:
        m = HEDGE.search(s)
        if m and not CLAIM.search(s):
            return True, f"uncertain wording: '{m.group(0)}'"

    return False, ""
