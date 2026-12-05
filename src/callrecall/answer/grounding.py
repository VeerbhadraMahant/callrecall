import re

_WORDS = {w: str(i) for i, w in enumerate([
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve"])}
_NEG = re.compile(r"\bno\b|\bnot\b|n't\b|\bnone\b|\bnever\b")
_POS = re.compile(r"\byes\b|\bis required\b|\bare required\b|\bneeds?\b|\brequires?\b|\brequired\b")


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("$", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # thousands separators
    t = re.sub(r"[^a-z0-9.\s]", " ", t)
    t = re.sub(r"\.(?!\d)", " ", t)  # keep decimal points only
    return " ".join(_WORDS.get(w, w) for w in t.split())


def polarity(text: str) -> str | None:
    """'no' if any negation cue is present (checked first), else 'yes' on a positive cue."""
    t = text.lower().replace("’", "'")
    if _NEG.search(t):
        return "no"
    return "yes" if _POS.search(t) else None


def matches(gold: str, text: str) -> bool:
    g = gold.strip().lower()
    if g in ("yes", "no"):
        return polarity(text) == g
    return f" {normalize(gold)} " in f" {normalize(text)} "


def score_answer(result: dict, hits: list[dict], gold_answer: str, gold_in_hits: bool) -> dict:
    """Rules (text is normalized: lowercase, punctuation stripped, "$" and thousands
    separators removed, number words zero..twelve become digits, so "$2,500" == "2500" and
    "tier two" == "tier 2"):
    - abstained_correctly: abstained == (not gold_in_hits); always a bool.
    - correct: the gold matches the answer text. Yes/No gold compares polarity: negation cues
      (no, not, n't, none, never) win, otherwise a positive cue (yes, required, need(s),
      require(s)) means yes. Other gold is a whole-word substring match. False if abstained.
    - cited_valid: at least one valid citation (hit or memory) and no invalid ones; None if
      abstained.
    - supported: correct and the gold also matches the text of at least one cited chunk;
      None if abstained. (Yes/No polarity on a chunk is heuristic: a chunk mentioning both
      cues reads as "no".)
    """
    abstained = bool(result["abstained"])
    out = {"cited_valid": None, "supported": None, "correct": False,
           "abstained_correctly": abstained == (not gold_in_hits)}
    if abstained:
        return out
    correct = matches(gold_answer, result["text"])
    cites = result["citations"]
    out["correct"] = correct
    out["cited_valid"] = bool((cites or result.get("memory_citations"))
                              and not result["invalid_citations"])
    out["supported"] = correct and any(matches(gold_answer, hits[n - 1]["text"]) for n in cites)
    return out
