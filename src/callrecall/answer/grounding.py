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
    t = re.sub(r"\b(\d{1,2}):00\b", r"\1", t)  # "8:00 am" == "8 am"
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


_NEG = re.compile(r"(?:\b(?:not|no|never)|n't)\s+(?:\w+\s+){0,2}?(?:required?|requires?|needs?|"
                  r"needed|covered|covers?|authori[sz]ation|auth|accept(?:s|ed)?|in[- ]network)\b"
                  r"|\bout[- ]of[- ]network\b")
_POS = re.compile(r"\b(?:required|requires?|needs?|needed|covered|covers|accept(?:s|ed)?|"
                  r"in[- ]network)\b")
_TRAIL = {"yes": "yes", "no": "no", "accepted": "yes", "not accepted": "no", "required": "yes",
          "not required": "no", "covered": "yes", "not covered": "no"}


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
    m = re.search(r":\s*(yes|no|(?:not )?(?:accepted|required|covered))\s*$", t)
    if m:
        return _TRAIL[m.group(1)]
    t = t.replace("not only", " ")
    rest = _NEG.sub(" ", t)
    neg, pos = rest != t, bool(_POS.search(rest))
    if neg and pos or not (neg or pos):
        return None
    return "no" if neg else "yes"


_POLAR_GOLD = {"yes": "yes", "required": "yes", "accepted": "yes", "covered": "yes",
               "no": "no", "not required": "no", "not accepted": "no", "not covered": "no"}
_UNIT_WORDS = {"mg", "mcg", "ml", "g", "day", "hour", "minute", "week", "month", "year", "am",
               "pm", "puff", "tablet", "package", "time", "refill", "unit"}
_FILLER = {"the", "a", "an", "of", "to", "is", "are", "was", "be", "been", "for", "on", "in", "at",
           "by", "with", "as", "per", "or", "and", "it", "its", "your", "you", "copay", "plan",
           "provider", "that", "this"}


def _stem(w: str) -> str:
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if len(w) > 4 and w.endswith(suf) and not w.endswith("ss"):
            w = w[: -len(suf)] + rep
            break
    return w[:-1] if len(w) > 3 and w.endswith("e") else w


def _facts(norm: str) -> set[tuple[str, str]]:
    """(number, unit) pairs from normalized text. Unit is "usd"/"pct" from the tag, a known unit
    word after the number (business/calendar skipped), "tier" before it, else ""."""
    toks = norm.split()
    out = set()
    for i, w in enumerate(toks):
        m = re.fullmatch(r"(usd)?(\d+(?:\.\d+)?)(pct)?", w)
        if not m:
            continue
        num = m.group(2).lstrip("0") or "0"
        unit = "usd" if m.group(1) else "pct" if m.group(3) else ""
        if not unit:
            j = i + 1
            while j < len(toks) and toks[j] in ("business", "calendar"):
                j += 1
            nxt = toks[j].rstrip("s") if j < len(toks) else ""
            if nxt in _UNIT_WORDS:
                unit = nxt
            elif i and toks[i - 1] == "tier":
                unit = "tier"
        out.add((num, unit))
    return out


def _numbers_ok(gold_facts: set, text_norm: str) -> bool:
    have = _facts(text_norm)
    for num, unit in gold_facts:
        ok = any(n == num and (u == unit or not unit or (unit == "usd" and not u))
                 for n, u in have)
        if not ok and num == "0":  # "$0 copay" / "0 refills" stated in words
            ok = bool(re.search(r"\b(no|none|free|waived|zero)\b", text_norm))
        if not ok:
            return False
    return True


# A word or number after one of these cues is negated or superseded, not asserted. "not" counts
# only after a comma, "but"/"and", "is/are/was/were/be" or at the start ("does not exceed 30
# days" keeps its number). The dropped span is up to 3 words.
_CUE = re.compile(
    r"\bno longer|\bpreviously|\bformerly|\binstead of|\brather than|\bexcept(?: for)?"
    r"|\b(?:down|up) from|\bused to be|\bbut not|\b(?:is|are|was|were|be|and) not"
    r"|(?:^|[,;(]\s*)not(?! (?:more|less|only|just|all)\b)")
_STOP = {"but", "instead", "rather", "now", "and"}
_FREQ_CANON = [  # normalized-text phrases -> one token per frequency, in priority order
    ("freqtwice", (r"\b(?:twice|2 times)(?: (?:a|per|each|every) day| daily)\b|\btwice\b"
                  r"|\bevery 12 hours\b")),
    ("freqthrice", (r"\b(?:thrice|3 times)(?: (?:a|per|each|every) day| daily)\b|\bthrice\b"
                   r"|\bevery 8 hours\b")),
    ("freqfour", (r"\b4 times(?: (?:a|per|each|every) day| daily)\b|\bevery 6 hours\b")),
    ("freqonce", (r"\b(?:once|1 time)(?: (?:a|per|each|every) day| daily)\b|\bonce\b"
                 r"|\bevery 24 hours\b|\bdaily\b|\bevery day\b|\bnightly\b")),
    ("freqweek", (r"\bweekly\b|\bonce (?:a|per|each|every) week\b")),
    ("freqmonth", (r"\bmonthly\b|\bonce (?:a|per|each|every) month\b"))]


def _drop_superseded(text: str) -> str:
    """Remove each cue and the value it negates: up to 4 words, ending at but/instead/rather/
    now/and, at a comma, semicolon, colon, closing paren or sentence end, and after the first
    token holding a digit ("not Tier 3 but Tier 2" keeps "Tier 2")."""
    t, out, pos = text.lower().replace("’", "'"), [], 0
    for m in _CUE.finditer(t):
        if m.start() < pos:
            continue
        out.append(t[pos:m.start()] + " ")
        i, n = m.end(), 0
        while n < 4 and (tok := re.compile(r"\s*(\S+)").match(t, i)):
            if tok.group(1).strip(",;:()!?.") in _STOP or not tok.group(1).strip(",;:()!?."):
                break
            i, n = tok.end(), n + 1
            if tok.group(1)[-1] in ",;:).!?" or any(c.isdigit() for c in tok.group(1)):
                break
        pos = i
    return "".join(out) + t[pos:]


def _canon_freq(norm: str) -> str:
    for tok, pat in _FREQ_CANON:
        norm = re.sub(pat, f" {tok} ", norm)
    return norm


def _freq(norm: str) -> set[str]:
    return {w for w in norm.split() if w.startswith("freq")}


def _words_ok(gold_norm: str, text_norm: str) -> bool:
    have = {_stem(w) for w in text_norm.split()}
    items = [i for i in re.split(r",|\band\b", gold_norm) if i.strip()]
    for item in items:
        need = {_stem(w) for w in item.split() if w not in _FILLER}
        if need and not need <= have:
            return False
    return bool(items)


def matches(gold: str, text: str, *, chunk: bool = False) -> bool:
    """Does `text` carry the gold fact? Order-free and fact-based; citation markers in `text`
    are stripped and parenthetical content in `gold` (procedure codes) is dropped first.
    1. Polarity golds (yes, no, required, not required, accepted, not accepted, covered, not
       covered) compare with the polarity of the text (first sentence; any sentence when
       `chunk`). Cues include accepts/in network (yes) and does not accept/out of network (no).
    2. If the gold has numbers, every one must appear in the text with the same unit ($, %, mg,
       days, hours, tier, ...); a unit-less gold number matches any unit, a "$" gold also
       matches a bare number. Non-numeric gold words are not required.
    Words and numbers the text negates or supersedes ("not a PPO", "previously Tier 2", "no
    longer", "instead of", "except", "but not") do not count as stated. Frequencies are canonical
    ("twice a day" == "every 12 hours" == "twice daily"); with a numeric gold a frequency in
    the text must be the gold one, and none stated passes.
    3. Otherwise every content word of the gold (stopwords and fillers such as the, a, copay,
       plan removed; simple plural and tense stemming) must appear in the text, in any order.
       A gold list is split on commas and "and" and every item must be covered."""
    g = re.sub(r"\([^)]*\)", " ", gold).strip().lower()
    text = strip_citations(text)
    if g in _POLAR_GOLD:
        parts = re.split(r"[.\n]", text) if chunk else [text]
        return any(polarity(p) == _POLAR_GOLD[g] for p in parts)
    gold_norm = _canon_freq(normalize(g))
    text_norm = _canon_freq(normalize(_drop_superseded(text)))
    gold_facts = _facts(gold_norm)
    if gold_facts:
        # a stated frequency must be the gold one; no stated frequency passes
        return _numbers_ok(gold_facts, text_norm) and (
            not _freq(text_norm) or _freq(gold_norm) <= _freq(text_norm))
    return _words_ok(gold_norm, text_norm)


def score_answer(result: dict, hits: list[dict], gold_answer: str, gold_in_hits: bool, *,
                 gold: dict | list[dict] | None = None) -> dict:
    """Rules. Citation markers ([1], [1, 2], [1-3], [memory:..]) are stripped from answer and
    chunk text before matching. Text is normalized: lowercase, punctuation stripped, thousands
    separators removed, cardinal words up to 999,999 become digits, and numbers keep a unit tag
    so "$25" != "25%": "$2,500" == "2500" == "two thousand five hundred", "$25.00" == "$25",
    "tier two" == "tier 2", "thirty days" == "30 days".
    - abstained_correctly: abstained == (not gold_in_hits); always a bool.
    - correct: the gold matches the answer text by the order-free, fact-based rules in
      `matches` (polarity golds, required numbers with units, required content words).
      False if abstained.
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
