import re

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
          "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
          "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_VAL = {w: i for i, w in enumerate(_UNITS)} | {w: i * 10 for i, w in enumerate(_TENS) if w}


def _words_to_digits(tokens: list[str]) -> list[str]:
    """Collapse runs of cardinal words (0-999) into digits: "one hundred twenty" -> "120"."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] not in _VAL:
            out.append(tokens[i])
            i += 1
            continue
        total = 0
        while i < len(tokens):
            w = tokens[i]
            if w == "and" and total and i + 1 < len(tokens) and tokens[i + 1] in _VAL:
                i += 1
            elif w in _VAL:
                total += _VAL[w]
                i += 1
            elif w == "hundred" and 0 < total < 10:
                total *= 100
                i += 1
            else:
                break
        out.append(str(total))
    return out


_NEG = re.compile(r"\bno\b|\bnot\b|n't\b|\bnone\b|\bnever\b")
_POS = re.compile(r"\byes\b|\bis required\b|\bare required\b|\bneeds?\b|\brequires?\b|\brequired\b")


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("$", "")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # thousands separators
    t = re.sub(r"[^a-z0-9.\s]", " ", t)
    t = re.sub(r"\.(?!\d)", " ", t)  # keep decimal points only
    return " ".join(_words_to_digits(t.split()))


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


def score_answer(result: dict, hits: list[dict], gold_answer: str, gold_in_hits: bool, *,
                 gold: dict | None = None) -> dict:
    """Rules (text is normalized: lowercase, punctuation stripped, "$" and thousands
    separators removed, cardinal words 0-999 become digits, so "$2,500" == "2500",
    "tier two" == "tier 2" and "thirty days" == "30 days"):
    - abstained_correctly: abstained == (not gold_in_hits); always a bool.
    - correct: the gold matches the answer text. Yes/No gold compares polarity: negation cues
      (no, not, n't, none, never) win, otherwise a positive cue (yes, required, need(s),
      require(s)) means yes. Other gold is a whole-word substring match. False if abstained.
    - cited_valid: at least one valid citation (hit or memory) and no invalid ones; None if
      abstained.
    - supported: correct and the gold also matches the text of at least one cited chunk;
      None if abstained. If gold={"source_path", "section"} is given, supported also needs a
      cited hit whose source_path and metadata["section"] equal it (so citing a different
      drug's chunk with the same Yes/No polarity is not supported).
    - cited_gold: with gold given, whether any cited hit is the gold chunk; None if abstained
      or gold is None. (Yes/No polarity on a chunk is heuristic: a chunk mentioning both
      cues reads as "no".)
    """
    abstained = bool(result["abstained"])
    out = {"cited_valid": None, "supported": None, "correct": False,
           "abstained_correctly": abstained == (not gold_in_hits)}
    if gold is not None:
        out["cited_gold"] = None
    if abstained:
        return out
    correct = matches(gold_answer, result["text"])
    cites = result["citations"]
    out["correct"] = correct
    out["cited_valid"] = bool((cites or result.get("memory_citations"))
                              and not result["invalid_citations"])
    out["supported"] = correct and any(matches(gold_answer, hits[n - 1]["text"]) for n in cites)
    if gold is not None:
        cited_gold = any(hits[n - 1]["source_path"] == gold["source_path"]
                         and (hits[n - 1].get("metadata") or {}).get("section") == gold["section"]
                         for n in cites)
        out["cited_gold"] = cited_gold
        out["supported"] = out["supported"] and cited_gold
    return out
