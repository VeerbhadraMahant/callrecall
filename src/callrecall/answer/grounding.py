import re

CITE_RE = re.compile(r"\s*\[(?:memory:[^\]]*|\d+(?:\s*[,\-–]\s*\d+)*)\]")

_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
          "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
          "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_VAL = {w: i for i, w in enumerate(_UNITS)} | {w: i * 10 for i, w in enumerate(_TENS) if w}
_NUM = r"\d+(?:\.\d+)?"


def strip_citations(text: str) -> str:
    return CITE_RE.sub("", text).strip()


def _words_to_digits(tokens: list[str]) -> list[str]:
    """Collapse runs of cardinal words (0-999999) into digits: "two thousand five hundred"
    -> "2500". "and" is only absorbed after hundred/thousand."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] not in _VAL:
            out.append(tokens[i])
            i += 1
            continue
        cur = tot = 0
        big = False
        while i < len(tokens):
            w = tokens[i]
            if w == "and" and big and i + 1 < len(tokens) and tokens[i + 1] in _VAL:
                i += 1
            elif w in _VAL:
                cur += _VAL[w]
                i += 1
            elif w == "hundred" and 0 < cur < 10:
                cur *= 100
                big = True
                i += 1
            elif w == "thousand" and 0 < cur < 1000:
                tot += cur * 1000
                cur = 0
                big = True
                i += 1
            else:
                break
        out.append(str(tot + cur))
    return out


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, words to digits, and tag units: "$25.00" -> "usd25",
    "25%" / "25 percent" -> "25pct". Days/hours stay as following words ("30 days")."""
    t = text.lower().replace("’", "'")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # thousands separators
    t = re.sub(r"(\d)\.0+\b", r"\1", t)
    t = t.replace("$", " usd ").replace("%", " pct ")
    t = re.sub(r"\bpercent\b", " pct ", t)
    t = re.sub(r"[^a-z0-9.\s]", " ", t)
    t = re.sub(r"\.(?!\d)", " ", t)  # keep decimal points only
    toks = _words_to_digits(t.split())
    out: list[str] = []
    for i, w in enumerate(toks):
        if w == "usd" and i + 1 < len(toks) and re.fullmatch(_NUM, toks[i + 1]):
            continue  # tag attaches to the number below
        if w == "pct" and out and re.fullmatch(_NUM, out[-1]):
            out[-1] += "pct"
        elif w in ("dollar", "dollars") and out and re.fullmatch(_NUM, out[-1]):
            out[-1] = "usd" + out[-1]
        elif re.fullmatch(_NUM, w) and i and toks[i - 1] == "usd":
            out.append("usd" + w)
        else:
            out.append(w)
    return " ".join(out)


_NEG = re.compile(r"(?:\b(?:not|no|never)|n't)\s+(?:\w+\s+){0,2}?"
                  r"(?:required?|requires?|needs?|needed|covered|covers?|authori[sz]ation|auth)\b")
_POS = re.compile(r"\b(?:required|requires?|needs?|needed|covered|covers)\b")


def polarity(text: str) -> str | None:
    """Yes/No polarity of the FIRST sentence of the text (citation markers ignored):
    1. a leading "yes"/"no" token wins ("not only" is not a negation);
    2. a trailing ": yes" / ": no" (formulary style) wins;
    3. otherwise negative cues (not/no/n't + required/need/covered/authorization) are removed
       and positive cues (required, need(s), requires, covered, covers) are looked for;
       negative-only gives "no", positive-only gives "yes".
    Both kinds of cue in one sentence ("you do not need to worry; yes it is required"), or
    neither, is ambiguous and returns None."""
    t = strip_citations(text).lower().replace("’", "'").strip()
    t = re.split(r"[.?!\n]", t, maxsplit=1)[0].strip()
    first = re.match(r"[a-z']+", t)
    word = first.group(0) if first else ""
    if word in ("yes", "yeah", "yep"):
        return "yes"
    if word in ("no", "nope") or (word == "not" and not t.startswith("not only")):
        return "no"
    m = re.search(r":\s*(yes|no)\s*$", t)
    if m:
        return m.group(1)
    t = t.replace("not only", " ")
    rest = _NEG.sub(" ", t)
    neg, pos = rest != t, bool(_POS.search(rest))
    if neg and pos or not (neg or pos):
        return None
    return "no" if neg else "yes"


def matches(gold: str, text: str, *, chunk: bool = False) -> bool:
    """Does `text` carry the gold answer? Yes/No gold compares polarity (any sentence when
    `chunk`, else the first). Other gold is a whole-token substring match after
    normalization; a "$" gold also accepts the bare number or "N dollars", a "%" gold only
    "%" / "percent"."""
    g = gold.strip().lower()
    text = strip_citations(text)
    if g in ("yes", "no"):
        parts = re.split(r"[.\n]", text) if chunk else [text]
        return any(polarity(p) == g for p in parts)
    cands = {normalize(gold)}
    cands |= {re.sub(r"\busd(?=\d)", "", c) for c in cands}
    nt = f" {normalize(text)} "
    return any(f" {c} " in nt for c in cands)


def score_answer(result: dict, hits: list[dict], gold_answer: str, gold_in_hits: bool, *,
                 gold: dict | list[dict] | None = None) -> dict:
    """Rules. Citation markers ([1], [1, 2], [1-3], [memory:..]) are stripped from answer and
    chunk text before matching. Text is normalized: lowercase, punctuation stripped, thousands
    separators removed, cardinal words up to 999,999 become digits, and numbers keep a unit tag
    so "$25" != "25%": "$2,500" == "2500" == "two thousand five hundred", "$25.00" == "$25",
    "tier two" == "tier 2", "thirty days" == "30 days".
    - abstained_correctly: abstained == (not gold_in_hits); always a bool.
    - correct: the gold matches the answer text. Yes/No gold compares the polarity of the
      answer's first sentence (see `polarity`). False if abstained.
    - cited_valid: at least one valid citation (hit or memory), no invalid hit citations and
      no invalid memory citations; None if abstained.
    - supported: correct and the gold also matches the text of at least one cited chunk;
      None if abstained. If gold={"source_path", "section"} is given, supported also needs a
      cited hit whose source_path and metadata["section"] equal it (so citing a different
      drug's chunk with the same Yes/No polarity is not supported).
    - gold may also be a list of such dicts (a fact stated in several documents); a cited hit
      matching any of them counts.
    - cited_gold: with gold given, whether any cited hit is the gold chunk; None if abstained
      or gold is None (absent when gold is None).
    """
    gold_answer = str(gold_answer)  # facts.jsonl stores some answers (refill counts) as ints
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
                              and not result["invalid_citations"]
                              and not result.get("invalid_memory_citations"))
    out["supported"] = correct and any(
        matches(gold_answer, hits[n - 1]["text"], chunk=True) for n in cites)
    if gold is not None:
        golds = [gold] if isinstance(gold, dict) else gold
        cited_gold = any(hits[n - 1]["source_path"] == g["source_path"]
                         and (hits[n - 1].get("metadata") or {}).get("section") == g["section"]
                         for n in cites for g in golds)
        out["cited_gold"] = cited_gold
        out["supported"] = out["supported"] and cited_gold
    return out
