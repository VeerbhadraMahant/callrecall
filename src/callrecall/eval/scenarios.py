"""Deterministic generator of scripted phone-call scenarios built from the gold facts."""

import json
import random
import re
from pathlib import Path

# type -> template. Slots: patient, plan, insurer, drug, proc, clinic, days, tier.
TEMPLATES = {
    "plan_type": "What type of plan is {plan}?",
    "deductible": "What is the deductible on {plan}?",
    "out_of_pocket_max": "What is the out-of-pocket maximum on {plan}?",
    "pcp_copay": "What is the primary care visit copay on {plan}?",
    "specialist_copay": "What is the specialist visit copay on {plan}?",
    "er_copay": "What is the emergency room copay on {plan}?",
    "urgent_care_copay": "What is the urgent care copay on {plan}?",
    "vision_allowance": "What is the annual vision exam allowance on {plan}?",
    "mail_order_days": "What is the maximum mail order supply on {plan}?",
    "tier_copay": "What is the copay for tier {tier} drugs on {plan}?",
    "formulary_tier": "What formulary tier is {drug} on {plan}?",
    "drug_prior_auth": "Does {drug} require prior authorization on {plan}?",
    "drug_quantity_limit": "What is the quantity limit for {drug} on {plan}?",
    "procedure_cost_share": "What is the member cost share for {proc} on {plan}?",
    "procedure_prior_auth": "Does {proc} need prior authorization on {plan}?",
    "pa_turnaround": "How long does {insurer} take to decide a prior authorization for {proc}?",
    "pa_required_documents":
        "What documents does {insurer} require for a prior authorization for {proc}?",
    "pa_submission_method": "How do I submit a prior authorization to {insurer}?",
    "appeal_deadline": "How long do I have to file an appeal with {insurer}?",
    "appeal_expedited_hours": "How quickly does {insurer} decide an expedited appeal?",
    "clinic_hours": "What are the hours at {clinic} on {days}?",
    "clinic_phone": "What is the front desk phone number for {clinic}?",
    "clinic_refill_days": "How long do prescription refill requests take at {clinic}?",
    "clinic_plan_accepted": "Does {clinic} accept {plan}?",
    "clinic_referral_required": "Does {clinic} require a referral to see a specialist on {plan}?",
    "patient_plan": "What insurance plan is {patient} on?",
    "patient_member_id": "What is the member ID for {patient}?",
    "patient_clinic": "Which clinic is {patient} registered with for primary care?",
    "patient_allergy": "What allergies does {patient} have?",
    "patient_medication_dose": "What dose of {drug} is {patient} taking?",
    "patient_refills_remaining": "How many refills does {patient} have left on {drug}?",
    "patient_pa_procedure": "What procedure does {patient} have a prior authorization request for?",
    "patient_pa_status": "What is the status of the prior authorization request for {patient}?",
}
SLOT_KEY = {"proc": "procedure"}  # slot name -> entity key when they differ
PRONOUNS = {"plan": ["that plan"], "drug": ["it", "the same drug"], "proc": ["that procedure"],
            "insurer": ["that insurer"], "clinic": ["that clinic"], "patient": ["the patient"]}
PATIENT_TYPES = ["patient_plan", "patient_member_id", "patient_clinic", "patient_allergy",
                 "patient_medication_dose", "patient_refills_remaining", "patient_pa_procedure",
                 "patient_pa_status"]
PLAN_TYPES = ["plan_type", "deductible", "out_of_pocket_max", "pcp_copay", "specialist_copay",
              "er_copay", "urgent_care_copay", "vision_allowance", "mail_order_days", "tier_copay"]
LOOKALIKES = [("hydroxyzine", "hydralazine"), ("Celebrex", "Celexa"),
              ("prednisone", "prednisolone"), ("atorvastatin", "rosuvastatin")]
# (kind, count); 50 scenarios in total
PLAN = [("patient", 11), ("drug", 13), ("procedure", 9), ("plan", 8), ("clinic", 6),
        ("appeal", 3)]
N_LOOKALIKE = 6  # of the drug scenarios


class Facts:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.by_type: dict[str, list[dict]] = {}
        for r in rows:
            self.by_type.setdefault(r["type"], []).append(r)

    def all(self, type_: str, **ent) -> list[dict]:
        return [r for r in self.by_type.get(type_, [])
                if all(r["entities"].get(k) == v for k, v in ent.items())]

    def one(self, type_: str, **ent) -> dict | None:
        found = self.all(type_, **ent)
        return found[0] if found else None


def _tier(fact: dict | None) -> int | None:
    m = re.search(r"Tier (\d+)", fact["answer_text"]) if fact else None
    return int(m.group(1)) if m else None


def _drug_facts(f: Facts, plan: str, drug: str) -> list[dict]:
    got = [f.one(t, plan=plan, drug=drug)
           for t in ("formulary_tier", "drug_prior_auth", "drug_quantity_limit")]
    return [x for x in got if x]


def _proc_facts(f: Facts, plan: str, insurer: str, code: str) -> list[dict]:
    got = [f.one("procedure_cost_share", plan=plan, code=code),
           f.one("procedure_prior_auth", plan=plan, code=code),
           f.one("pa_turnaround", insurer=insurer, code=code),
           f.one("pa_required_documents", insurer=insurer, code=code)]
    return [x for x in got if x]


def _codes(f: Facts, insurer: str) -> list[str]:
    return sorted({r["entities"]["code"] for r in f.all("pa_turnaround", insurer=insurer)
                   if "code" in r["entities"]})


def _insurer(f: Facts, plan: str) -> str:
    return f.one("plan_type", plan=plan)["entities"]["insurer"]


def _patient(f: Facts, j: int, rng: random.Random):
    pid = sorted({r["entities"]["patient_id"] for r in f.by_type["patient_plan"]})[
        (j * 5 + rng.randrange(2)) % 12]
    anchor = PATIENT_TYPES[j % len(PATIENT_TYPES)]
    plan = f.one("patient_plan", patient_id=pid)["answer"]
    drugs = sorted({r["entities"]["drug"] for r in f.all("patient_medication_dose", patient_id=pid)})
    drug = rng.choice(drugs)
    status = f.one("patient_pa_status", patient_id=pid)

    def pfact(t):
        if t in ("patient_medication_dose", "patient_refills_remaining"):
            return f.one(t, patient_id=pid, drug=drug)
        return f.one(t, patient_id=pid)

    others = [t for t in PATIENT_TYPES if t != anchor]
    chosen = [anchor, *rng.sample(others, 2)]
    plan_facts = [f.one("deductible", plan=plan), f.one("pcp_copay", plan=plan),
                  f.one("formulary_tier", plan=plan, drug=drug),
                  f.one("drug_prior_auth", plan=plan, drug=drug),
                  f.one("procedure_prior_auth", plan=plan, code=status["entities"]["code"])]
    rng.shuffle(plan_facts)
    n = rng.choice([4, 5, 6])
    return pid, [pfact(t) for t in chosen] + [x for x in plan_facts if x][: n - 3], False


def _drug(f: Facts, j: int, rng: random.Random):
    plans = sorted({r["entities"]["plan"] for r in f.by_type["plan_type"]})
    drugs = sorted({r["entities"]["drug"] for r in f.by_type["formulary_tier"]})
    plan = rng.choice(plans)
    insurer = _insurer(f, plan)
    if j < N_LOOKALIKE:
        a, b = LOOKALIKES[j % len(LOOKALIKES)]
        if j >= len(LOOKALIKES):
            a, b = b, a
        facts = _drug_facts(f, plan, a) + _drug_facts(f, plan, b)
        return None, facts[: rng.choice([5, 6])], True
    drug = rng.choice(drugs)
    base = _drug_facts(f, plan, drug)
    rng.shuffle(base)
    code = rng.choice(_codes(f, insurer))
    extra = [f.one("tier_copay", plan=plan, tier=_tier(f.one("formulary_tier", plan=plan, drug=drug))),
             f.one("pa_turnaround", insurer=insurer, code=code),
             f.one("pa_required_documents", insurer=insurer, code=code)]
    return None, (base + [x for x in extra if x])[: rng.choice([4, 5, 6])], False


def _procedure(f: Facts, j: int, rng: random.Random):
    plans = sorted({r["entities"]["plan"] for r in f.by_type["plan_type"]})
    plan = plans[j % len(plans)]
    insurer = _insurer(f, plan)
    codes = sorted({r["entities"]["code"] for r in f.all("procedure_cost_share", plan=plan)})
    code = rng.choice(codes)
    pool = _proc_facts(f, plan, insurer, code) + [
        f.one("pa_submission_method", insurer=insurer), f.one("deductible", plan=plan)]
    pool = [x for x in pool if x]
    k = j % 5  # rotate so the first turn (and any dropped tail) varies
    return None, (pool[k:] + pool[:k])[: rng.choice([4, 5, 6])], False


def _plan(f: Facts, j: int, rng: random.Random):
    plans = sorted({r["entities"]["plan"] for r in f.by_type["plan_type"]})
    plan = plans[j % len(plans)]
    pool = [f.one(t, plan=plan, **({"tier": 1 + j % 3} if t == "tier_copay" else {}))
            for t in PLAN_TYPES]
    k = (j * 5) % len(pool)  # stride 5 with n >= 5 covers every plan fact type
    return None, [x for x in (pool[k:] + pool[:k]) if x][: rng.choice([5, 6])], False


def _clinic(f: Facts, j: int, rng: random.Random):
    clinic = sorted({r["entities"]["clinic"] for r in f.by_type["clinic_phone"]})[j % 2]
    plans = sorted({r["entities"]["plan"] for r in f.all("clinic_plan_accepted", clinic=clinic)})
    plan = plans[(j * 2 + rng.randrange(3)) % len(plans)]
    pool = f.all("clinic_hours", clinic=clinic) + [
        f.one("clinic_phone", clinic=clinic), f.one("clinic_refill_days", clinic=clinic),
        f.one("clinic_plan_accepted", clinic=clinic, plan=plan),
        f.one("clinic_referral_required", clinic=clinic, plan=plan)]
    k = (j // 2 * 3) % len(pool)
    return None, [x for x in (pool[k:] + pool[:k]) if x][: rng.choice([4, 5, 6])], False


def _appeal(f: Facts, j: int, rng: random.Random):
    insurer = sorted({r["entities"]["insurer"] for r in f.by_type["appeal_deadline"]})[j % 3]
    code = rng.choice(_codes(f, insurer))
    pool = [f.one("appeal_deadline", insurer=insurer),
            f.one("appeal_expedited_hours", insurer=insurer),
            f.one("pa_submission_method", insurer=insurer),
            f.one("pa_turnaround", insurer=insurer, code=code),
            f.one("pa_required_documents", insurer=insurer, code=code)]
    k = j % 2
    return None, [x for x in (pool[k:] + pool[:k]) if x][: rng.choice([4, 5])], False


BUILDERS = {"patient": _patient, "drug": _drug, "procedure": _procedure, "plan": _plan,
            "clinic": _clinic, "appeal": _appeal}


def _render(facts: list[dict], patient_id: str | None, sid: str, rng: random.Random) -> list[dict]:
    """Fill the templates. A slot already mentioned in the call becomes a pronoun in `question`;
    `standalone` always names everything."""
    seen: dict[str, str] = {}
    turns = []
    for i, fact in enumerate(facts, start=1):
        ent = fact["entities"]
        tmpl = TEMPLATES[fact["type"]]
        full, short = {}, {}
        for slot in re.findall(r"{(\w+)}", tmpl):
            val = str(ent[SLOT_KEY.get(slot, slot)])
            full[slot] = val
            if slot in PRONOUNS and seen.get(slot) == val:
                short[slot] = rng.choice(PRONOUNS[slot])
            elif slot in ("plan", "clinic") and patient_id and "patient" in seen:
                short[slot] = f"the patient's {slot}"
            else:
                short[slot] = val
        seen.update(full)
        prefix = rng.choice(["", "hi, ", "quick question, "] if i == 1
                            else ["", "and ", "ok and ", "also "])
        turns.append({
            "turn_id": f"{sid}-T{i}", "fact_id": fact["fact_id"], "type": fact["type"],
            "question": (prefix + tmpl.format(**short)).lower().rstrip("?"),
            "standalone": tmpl.format(**full),
            "gold": {"source_path": fact["source_path"], "section": fact["section"]},
            "answer": fact["answer"], "answer_text": fact["answer_text"],
        })
    return turns


def generate(facts_path: str | Path, seed: int = 7) -> list[dict]:
    with open(facts_path, encoding="utf-8") as fh:
        facts = Facts([json.loads(line) for line in fh if line.strip()])
    rng = random.Random(seed)
    out, idx = [], 0
    for kind, count in PLAN:
        for j in range(count):
            idx += 1
            sid = f"S{idx:02d}"
            pid, chosen, lookalike = BUILDERS[kind](facts, j, rng)
            out.append({"scenario_id": sid, "kind": kind, "lookalike": lookalike,
                        "patient_id": pid, "turns": _render(chosen, pid, sid, rng)})
    missing = set(TEMPLATES) - {t["type"] for s in out for t in s["turns"]}
    if missing:
        raise RuntimeError(f"fact types not covered: {sorted(missing)}")
    return out


def write(scenarios: list[dict], out: str | Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(s) + "\n" for s in scenarios)


def load(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
