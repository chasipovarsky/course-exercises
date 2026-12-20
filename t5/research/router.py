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


def route_with_reason(question: str) -> tuple[str, str]:
    """The model for this question and the rule that chose it (for the notes and the report)."""
    for pattern, why in MULTI_PART:
        if pattern.search(question):
            return SONNET, f"multi-part: {why}"
    m = PRICE.search(question)
    if m:
        return SONNET, f"price: '{m.group(0)}'"
    return HAIKU, "default: a single, non-price question"


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Decided from the question's text alone (rules above); never from the dataset's metadata."""
    return route_with_reason(question)[0]


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    # TODO: return (True, "why") when the answer looks unreliable. Ideas: a cited doc that was never fetched;
    # a cited doc whose status is superseded (corpus().docs[doc_id].status); a question with several parts
    # (split_parts) and fewer claims than parts. Otherwise (False, "").
    return False, ""
