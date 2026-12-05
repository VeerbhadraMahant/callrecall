"""Equivalent gold sections for a fact.

The primary gold is the fact's own (source_path, section). A further section is added as an
equivalent only when it states the same fact:

(a) another row in facts.jsonl has the same type, the same entities and the same answer
    (its section is an equivalent); or
(b) for the prior-authorization fact types (drug_prior_auth, procedure_prior_auth,
    pa_submission_method, pa_turnaround, pa_required_documents), a corpus section parsed with
    the project's own parsers contains every entity name of the fact (drug, procedure, plan,
    insurer, whole word, case-insensitive) AND the fact's statement verbatim. The statement is the
    fact's answer_text, except drug_prior_auth, where it is the document's own phrasing
    "<plan>: prior authorization required" or "<plan>: prior authorization not required"
    (the plan name is part of the phrase, so another plan never qualifies, and "required" never
    matches "not required").

Other fact types use rule (a) only. Naming the entities is mandatory, so a section about a
different drug, plan or procedure never qualifies.
"""

import json
import re
from pathlib import Path

from callrecall.ingest.parse import parse_markdown, parse_pdf

RULE_B_TYPES = {"drug_prior_auth", "procedure_prior_auth", "pa_submission_method",
                "pa_turnaround", "pa_required_documents"}
NAME_KEYS = ("drug", "procedure", "plan", "insurer")


def load_sections(corpus: Path) -> list[dict]:
    out = []
    for p in sorted(corpus.rglob("*")):
        if p.suffix not in (".md", ".pdf") or p.name == "README.md":
            continue
        title, _, secs = (parse_pdf(p) if p.suffix == ".pdf"
                          else parse_markdown(p.read_text(encoding="utf-8")))
        rel = p.relative_to(corpus).as_posix()
        out += [{"source_path": rel, "section": h, "text": f"{title}\n{h}\n{body}".lower()}
                for h, body, _ in secs if body]
    return out


def _statement(fact: dict) -> str:
    if fact["type"] == "drug_prior_auth":
        neg = "" if fact["answer"] == "Yes" else "not "
        return f"{fact['entities']['plan']}: prior authorization {neg}required"
    return fact["answer_text"]


def _states(fact: dict, text: str) -> bool:
    names = [fact["entities"][k] for k in NAME_KEYS if k in fact["entities"]]
    return (all(re.search(rf"(?<!\w){re.escape(n.lower())}(?!\w)", text) for n in names)
            and _statement(fact).lower() in text)


class Golds:
    def __init__(self, facts: list[dict], sections: list[dict]):
        self.sections = sections
        self.same: dict[tuple, list[dict]] = {}
        for r in facts:
            self.same.setdefault(self._key(r), []).append(r)

    @staticmethod
    def _key(r: dict) -> tuple:
        return (r["type"], json.dumps(r["entities"], sort_keys=True), r["answer"])

    def of(self, fact: dict) -> list[dict]:
        """[primary, *equivalents], each {source_path, section}."""
        out = [{"source_path": fact["source_path"], "section": fact["section"]}]
        cands = [{"source_path": r["source_path"], "section": r["section"]}
                 for r in self.same[self._key(fact)]]
        if fact["type"] in RULE_B_TYPES:
            cands += [{"source_path": s["source_path"], "section": s["section"]}
                      for s in self.sections if _states(fact, s["text"])]
        for c in cands:
            if c not in out:
                out.append(c)
        return out
