"""Deterministic synthetic corpus generator. All insurers, clinics, patients and codes are invented.

Same seed gives the same text, and facts.jsonl records every atomic fact written.
Headings in PDFs are rendered as "Section <n>: <title>"; the chunker relies on that marker.
"""

import json
import random
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

# name, generic, class, base tier, typical dose
DRUGS = [
    ("hydroxyzine", None, "antihistamine for itching and anxiety", 1, "25 mg three times daily"),
    ("hydralazine", None, "vasodilator for high blood pressure", 1, "25 mg twice daily"),
    ("Celebrex", "celecoxib", "anti-inflammatory for arthritis", 3, "200 mg once daily"),
    ("Cerebyx", "fosphenytoin", "injectable anticonvulsant", 4, "150 mg PE per dose"),
    ("Zyrtec", "cetirizine", "antihistamine for allergies", 2, "10 mg once daily"),
    ("Zantac", "ranitidine", "acid reducer", 2, "150 mg twice daily"),
    ("metformin", None, "oral diabetes medicine", 1, "500 mg twice daily"),
    ("metoprolol", None, "beta blocker for heart rate", 1, "50 mg twice daily"),
    ("Humalog", "insulin lispro", "rapid-acting insulin", 3, "8 units with meals"),
    ("Humulin", "human insulin", "human insulin", 2, "10 units before breakfast"),
    ("Lamictal", "lamotrigine", "anticonvulsant and mood stabilizer", 3, "100 mg twice daily"),
    ("Lamisil", "terbinafine", "antifungal", 2, "250 mg once daily"),
    ("prednisone", None, "oral corticosteroid", 1, "10 mg once daily"),
    ("prednisolone", None, "oral corticosteroid solution", 2, "15 mg once daily"),
    ("Lasix", "furosemide", "loop diuretic", 2, "40 mg once daily"),
    ("Lanoxin", "digoxin", "cardiac glycoside", 2, "0.125 mg once daily"),
    ("Celexa", "citalopram", "antidepressant", 2, "20 mg once daily"),
    ("lisinopril", None, "ACE inhibitor for blood pressure", 1, "10 mg once daily"),
    ("atorvastatin", None, "statin for cholesterol", 1, "20 mg at bedtime"),
    ("rosuvastatin", None, "statin for cholesterol", 1, "10 mg at bedtime"),
    ("sertraline", None, "antidepressant", 1, "50 mg once daily"),
    ("amlodipine", None, "calcium channel blocker", 1, "5 mg once daily"),
    ("losartan", None, "angiotensin receptor blocker", 1, "50 mg once daily"),
    ("levothyroxine", None, "thyroid replacement", 1, "75 mcg every morning"),
    ("omeprazole", None, "proton pump inhibitor", 1, "20 mg before breakfast"),
    ("gabapentin", None, "nerve pain medicine", 1, "300 mg three times daily"),
    ("amoxicillin", None, "penicillin-type antibiotic", 1, "500 mg three times daily"),
    ("azithromycin", None, "macrolide antibiotic", 1, "250 mg once daily for 5 days"),
    ("albuterol", None, "rescue inhaler", 2, "2 puffs every 4 hours as needed"),
    ("Advair", "fluticasone-salmeterol", "maintenance inhaler", 3, "1 puff twice daily"),
    ("Eliquis", "apixaban", "anticoagulant", 3, "5 mg twice daily"),
    ("Xarelto", "rivaroxaban", "anticoagulant", 3, "20 mg with evening meal"),
    ("Ozempic", "semaglutide", "weekly GLP-1 injection", 4, "0.5 mg once weekly"),
    ("Jardiance", "empagliflozin", "SGLT2 inhibitor", 3, "10 mg once daily"),
    ("Trulicity", "dulaglutide", "weekly GLP-1 injection", 4, "1.5 mg once weekly"),
    ("Lantus", "insulin glargine", "long-acting insulin", 3, "20 units at bedtime"),
    ("Humira", "adalimumab", "TNF inhibitor injection", 4, "40 mg every other week"),
    ("Enbrel", "etanercept", "TNF inhibitor injection", 4, "50 mg once weekly"),
    ("Dupixent", "dupilumab", "biologic for eczema and asthma", 4, "300 mg every 2 weeks"),
    ("Cymbalta", "duloxetine", "antidepressant and nerve pain medicine", 3, "60 mg once daily"),
    ("Seroquel", "quetiapine", "antipsychotic", 3, "100 mg at bedtime"),
]
CONFUSABLE_PAIRS = [
    ("hydroxyzine", "hydralazine"), ("Celebrex", "Cerebyx"), ("Zyrtec", "Zantac"),
    ("metformin", "metoprolol"), ("Humalog", "Humulin"), ("Lamictal", "Lamisil"),
    ("prednisone", "prednisolone"), ("Lasix", "Lanoxin"), ("Celexa", "Celebrex"),
]

# name, class (major, imaging, minor, screening)
PROCEDURES = [
    ("MRI of the brain with and without contrast", "imaging"),
    ("MRI of the lumbar spine", "imaging"),
    ("MRI of the knee", "imaging"),
    ("CT scan of the abdomen and pelvis with contrast", "imaging"),
    ("low-dose CT lung screening", "screening"),
    ("PET scan for cancer staging", "imaging"),
    ("transthoracic echocardiogram", "imaging"),
    ("cardiac stress test", "imaging"),
    ("diagnostic colonoscopy", "minor"),
    ("screening colonoscopy", "screening"),
    ("upper GI endoscopy", "minor"),
    ("knee arthroscopy", "major"),
    ("total knee replacement", "major"),
    ("total hip replacement", "major"),
    ("cataract removal with lens implant", "major"),
    ("in-lab sleep study polysomnography", "imaging"),
    ("home sleep apnea test", "minor"),
    ("physical therapy evaluation", "minor"),
    ("sleeve gastrectomy for obesity", "major"),
    ("lumbar epidural steroid injection", "minor"),
    ("screening mammogram", "screening"),
    ("bone density DEXA scan", "screening"),
    ("carpal tunnel release surgery", "major"),
    ("tonsillectomy", "major"),
    ("inguinal hernia repair", "major"),
    ("cardiac catheterization", "major"),
    ("BRCA genetic testing", "minor"),
    ("gallbladder removal cholecystectomy", "major"),
]
PA_PROB = {"major": 0.85, "imaging": 0.55, "minor": 0.3, "screening": 0.05}
PROC_COST = {
    "major": ["40% coinsurance after deductible", "30% coinsurance after deductible",
              "20% coinsurance after deductible"],
    "imaging": ["$400 copay", "$250 copay", "$150 copay"],
    "minor": ["$75 copay", "$50 copay", "$30 copay"],
    "screening": ["$0 copay as a preventive benefit"] * 3,
}
CRITERIA = {
    "major": "a specialist evaluation within the past 90 days, at least {n} months of documented "
             "conservative treatment, and supporting imaging or lab results",
    "imaging": "a documented clinical indication, a recent office visit note, and a record that "
               "lower-cost testing was tried or ruled out",
    "minor": "a diagnosis code that supports medical necessity and the ordering provider's notes "
             "from the last 60 days",
    "screening": "member age and risk factors that meet the plan's preventive schedule",
}
DOC_POOL = ["recent clinic visit note", "diagnosis code list", "imaging report", "lab results",
            "specialist referral letter", "medication history", "physical therapy records",
            "signed member consent form", "letter of medical necessity"]
TURNAROUNDS = ["2 business days", "3 business days", "5 business days", "7 business days",
               "10 business days", "14 calendar days"]
QUANTITY_LIMITS = ["30 per 30 days", "60 per 30 days", "90 per 90 days", "no quantity limit",
                   "1 package per 28 days"]

# key, name, phone, fax, portal, appeal days, expedited hours, plans: (suffix, type, level)
INSURERS = {
    "northbridge": ("Northbridge Health", "800-555-0111", "800-555-0112", "NorthLink", 180, 72,
                    [("Silver PPO", "PPO", 1), ("Gold PPO", "PPO", 2), ("Bronze HMO", "HMO", 0)]),
    "cedarline": ("Cedarline Mutual", "800-555-0121", "800-555-0122", "CedarDesk", 90, 48,
                  [("Essential HMO", "HMO", 0), ("Select PPO", "PPO", 1)]),
    "harborview": ("Harborview Care", "800-555-0131", "800-555-0132", "HarborPortal", 60, 72,
                   [("Basic HMO", "HMO", 0), ("Premier PPO", "PPO", 2)]),
}
CLINICS = {
    "willowbrook": ("Willowbrook Family Clinic", "555-0140", "555-0141"),
    "stonegate": ("Stonegate Internal Medicine", "555-0150", "555-0151"),
}
PATIENT_NAMES = ["Ima Sample", "Jordan Placeholder", "Riley Testcase", "Morgan Fakename",
                 "Casey Notreal", "Taylor Mockerson", "Jamie Dummyfield", "Avery Syntheta",
                 "Quinn Fictwell", "Drew Imaginary", "Sam Pretendly", "Robin Examplar"]
ALLERGIES = ["penicillin", "sulfa drugs", "latex", "codeine", "shellfish", "no known drug allergies"]
COVERED = [
    "preventive care and annual wellness exams", "primary care office visits",
    "specialist office visits", "emergency room care", "urgent care visits", "hospital inpatient stays",
    "outpatient surgery", "diagnostic imaging and laboratory tests", "maternity and newborn care",
    "mental health and substance use treatment", "physical and occupational therapy",
    "skilled nursing facility care up to 60 days", "home health care", "hospice care",
    "durable medical equipment such as walkers and CPAP machines", "ambulance transportation",
    "childhood immunizations", "telehealth visits", "dialysis", "chemotherapy and radiation",
    "prescription drugs listed on the formulary", "diabetes supplies and education",
    "rehabilitation services", "allergy testing and injections", "pediatric vision exams",
    "genetic counseling when medically necessary", "organ transplant evaluation",
    "second opinions from in-network specialists",
]
EXCLUDED = [
    "cosmetic surgery that is not medically necessary", "experimental or investigational treatments",
    "long-term custodial care", "weight loss programs without a clinical diagnosis",
    "services received outside the United States except emergencies",
    "private-duty nursing", "routine foot care without a diagnosis of diabetes",
    "hearing aids for adults", "infertility treatments", "acupuncture", "massage therapy",
    "non-emergency transportation", "over-the-counter items not on the formulary",
    "personal comfort items during a hospital stay", "services covered by workers compensation",
    "dental implants", "orthodontia for adults", "reversal of sterilization",
    "charges for missed appointments", "treatment from non-network providers on HMO plans",
]


@dataclass
class Doc:
    path: str
    doc_type: str
    title: str
    meta: dict
    sections: list = field(default_factory=list)  # (heading, body)

    def add(self, heading: str, body: str) -> str:
        self.sections.append((heading, body))
        return heading


class Corpus:
    def __init__(self, seed: int):
        self.seed = seed
        self.docs: list[Doc] = []
        self.facts: list[dict] = []

    def rng(self, *key) -> random.Random:
        return random.Random(f"{self.seed}:" + ":".join(map(str, key)))

    def doc(self, path, doc_type, title, **meta) -> Doc:
        d = Doc(path, doc_type, title, {"doc_type": doc_type, **meta})
        self.docs.append(d)
        return d

    def fact(self, ftype, doc: Doc, heading, entities, answer, text):
        body = dict(doc.sections).get(heading, "")
        assert text in body, (ftype, doc.path, heading, text)
        self.facts.append({
            "fact_id": f"F{len(self.facts) + 1:05d}", "type": ftype, "entities": entities,
            "answer": answer, "answer_text": text, "source_path": doc.path, "section": heading,
        })


def _code(i: int) -> str:
    # 02000-09999: a numeric range with no real CPT Category I codes, so these are clearly synthetic
    return f"{2000 + (i * 397) % 8000:05d}"


def _plans():
    for ikey, (iname, *_rest, plans) in INSURERS.items():
        for suffix, ptype, level in plans:
            yield {"insurer": ikey, "insurer_name": iname, "name": f"{iname} {suffix}",
                   "slug": f"{ikey}-{suffix.lower().replace(' ', '-')}", "type": ptype,
                   "level": level}


def _benefit_tables(c: Corpus, plans):
    """Per-plan drug and procedure outcomes, decided once so every document agrees."""
    drug, proc = {}, {}
    for p in plans:
        for name, _g, _c, base, _d in DRUGS:
            r = c.rng("drug", p["slug"], name)
            tier = min(4, max(1, base + r.choice([-1, 0, 0, 0, 1])))
            if tier >= 3 and r.random() < 0.12:
                drug[p["slug"], name] = (None, None, "none")
                continue
            pa = r.random() < {1: 0.03, 2: 0.12, 3: 0.55, 4: 0.8}[tier]
            drug[p["slug"], name] = (tier, pa, r.choice(QUANTITY_LIMITS))
        for i, (name, cls) in enumerate(PROCEDURES):
            r = c.rng("proc", p["slug"], name)
            proc[p["slug"], name] = (r.random() < PA_PROB[cls], PROC_COST[cls][p["level"]], _code(i))
    return drug, proc


def _disp(d) -> str:
    return f"{d[0]} ({d[1]})" if d[1] else d[0]


def _policy(c, p, drug, proc):
    iname, phone, _fax, _portal, *_ = INSURERS[p["insurer"]]
    lvl = p["level"]
    meta = {"insurer": p["insurer"], "plan": p["slug"]}
    d = c.doc(f"policies/{p['slug']}.pdf", "policy", f"{p['name']} Evidence of Coverage", **meta)
    h = d.add("1: About this plan", f"This document describes coverage under {p['name']}, a "
              f"{p['type']} plan offered by {iname} for plan year 2027. Member services: {phone}. "
              + ("Members choose a primary care provider and need a referral for specialists."
                 if p["type"] == "HMO" else "Members may see in-network specialists without a referral."))
    c.fact("plan_type", d, h, {"insurer": iname, "plan": p["name"]}, p["type"],
           f"a {p['type']} plan")
    r = c.rng("policy", p["slug"])
    notes = ["no prior authorization is needed", "some limits apply as described in the member handbook",
             "the cost counts toward the out-of-pocket maximum", "ask member services for details"]
    d.add("2: Covered services", f"{p['name']} covers these services. " + " ".join(
        f"{x[0].upper() + x[1:]} is covered when medically necessary and received from an in-network "
        f"provider; {r.choice(notes)}." for x in COVERED))
    d.add("3: Cost sharing", "This section lists what members pay. Amounts apply to in-network care.")
    ded = [5000, 2500, 1000][lvl] + {"northbridge": 0, "cedarline": 250, "harborview": 500}[p["insurer"]]
    cp = lambda xs: f"${xs[lvl]} copay"
    oop = f"${ded * 2 + 1500:,}"
    items = [
        ("deductible", "Deductible", f"The annual deductible is ${ded:,} per member.", f"${ded:,}"),
        ("out_of_pocket_max", "Out-of-pocket maximum",
         f"The annual out-of-pocket maximum is {oop} per member.", oop),
        ("pcp_copay", "Primary care visit", f"A primary care visit costs a {cp([45, 30, 20])}.",
         cp([45, 30, 20])),
        ("specialist_copay", "Specialist visit",
         f"A specialist visit costs a {cp([90, 60, 40])}.", cp([90, 60, 40])),
        ("er_copay", "Emergency room",
         f"An emergency room visit costs a {cp([500, 350, 250])}, waived if admitted.",
         cp([500, 350, 250])),
        ("urgent_care_copay", "Urgent care",
         f"An urgent care visit costs a {cp([100, 75, 50])}.", cp([100, 75, 50])),
    ]
    for n, (ftype, name, body, ans) in enumerate(items, 1):
        h = d.add(f"3.{n}: {name}", f"{p['name']}. {body}")
        c.fact(ftype, d, h, {"insurer": iname, "plan": p["name"]}, ans, ans)
    d.add("4: Exclusions", f"{p['name']} does not cover the following. " + " ".join(
        f"{x[0].upper() + x[1:]} is excluded from coverage and the member pays the full cost."
        for x in EXCLUDED))
    d.add("5: Prior authorization for procedures", "Some procedures need approval from the plan before "
          "they are performed. Each entry below gives the procedure code, whether approval is required, "
          "and what the member pays. Procedure codes in this document are invented for illustration.")
    for n, (name, _cls) in enumerate(PROCEDURES, 1):
        pa, cost, code = proc[p["slug"], name]
        h = d.add(f"5.{n}: {name} (code {code})",
                  f"{p['name']} entry for {name}, procedure code {code}. Prior authorization is "
                  f"{'required' if pa else 'not required'} on this plan. Member cost share: {cost}.")
        c.fact("procedure_cost_share", d, h, {"insurer": iname, "plan": p["name"], "procedure": name,
               "code": code}, cost, f"Member cost share: {cost}")
    tc = [["$15", "$10", "$5"], ["$45", "$35", "$25"], ["$90", "$70", "$50"],
          ["30% up to $250", "25% up to $250", "20% up to $250"]]
    h = d.add("6: Pharmacy formulary",
              f"{p['name']} sorts covered drugs into four tiers. " + " ".join(
                  f"Tier {t}: {tc[t - 1][lvl]} {'per fill' if t < 4 else 'coinsurance'}."
                  for t in range(1, 5)) + " Tier 1 is mostly generics and tier 4 is specialty drugs. "
              "Some drugs need prior authorization or have quantity limits.")
    for t in range(1, 5):
        c.fact("tier_copay", d, h, {"insurer": iname, "plan": p["name"], "tier": t}, tc[t - 1][lvl],
               f"Tier {t}: {tc[t - 1][lvl]}")
    for n, dr in enumerate(DRUGS, 1):
        tier, pa, ql = drug[p["slug"], dr[0]]
        status = f"Tier {tier}" if tier else "Not covered"
        pas = "Not applicable" if tier is None else ("Yes" if pa else "No")
        body = (f"{p['name']} formulary entry for {_disp(dr)} (drug type: {dr[2]}). "
                f"Coverage status: {status}. Prior authorization required: {pas}. Quantity limit: {ql}.")
        h = d.add(f"6.{n}: Formulary entry for {_disp(dr)}", body)
        ent = {"insurer": iname, "plan": p["name"], "drug": dr[0]}
        c.fact("formulary_tier", d, h, ent, status, f"Coverage status: {status}")
        c.fact("drug_prior_auth", d, h, ent, pas, f"Prior authorization required: {pas}")
        if tier:
            c.fact("drug_quantity_limit", d, h, ent, ql, f"Quantity limit: {ql}")
    d.add("7: Glossary", f"Plain-language definitions of terms used in {p['name']} documents.")
    for n, (term, meaning) in enumerate(GLOSSARY, 1):
        d.add(f"7.{n}: Glossary term {term}", f"In {p['name']}, {term.lower()} means {meaning}.")


GLOSSARY = [
    ("Copay", "a fixed dollar amount a member pays for a covered service"),
    ("Coinsurance", "a percentage of the allowed amount a member pays after the deductible"),
    ("Deductible", "the amount a member pays each year before the plan starts to share costs"),
    ("Allowed amount", "the maximum the plan pays a network provider for a covered service"),
    ("In-network", "a provider that has a contract with the plan"),
    ("Formulary", "the list of drugs the plan covers, sorted into tiers"),
    ("Step therapy", "a rule that requires trying a lower-cost drug before a higher-cost one"),
    ("Quantity limit", "the most of a drug the plan covers in a set period"),
    ("Prior authorization", "approval from the plan that must be obtained before a service"),
    ("Referral", "a written order from a primary care provider to see a specialist"),
    ("Medical necessity", "care that is needed to diagnose or treat a condition under accepted practice"),
    ("Explanation of benefits", "a statement showing what the plan paid and what the member owes"),
]


def _rules(c, ikey, plans, drug, proc):
    iname, phone, fax, portal, *_ = INSURERS[ikey]
    mine = [p for p in plans if p["insurer"] == ikey]
    subm = (f"Preferred submission method: the {portal} provider portal. Fax {fax} is accepted as a "
            f"backup, and the provider line is {phone}. Urgent requests are decided within 24 hours.")
    for kind in ("procedures", "drugs"):
        d = c.doc(f"prior_auth/{ikey}-{kind}.md", "prior_auth_rules",
                  f"{iname} prior authorization rules for {kind}", insurer=ikey)
        h = d.add("How to submit", subm if kind == "procedures" else subm + " Pharmacy requests may "
                  "also be started by the dispensing pharmacy.")
        c.fact("pa_submission_method", d, h, {"insurer": iname}, f"the {portal} provider portal",
               f"Preferred submission method: the {portal} provider portal")
        names = [(n, cl) for n, cl in PROCEDURES] if kind == "procedures" else [(x[0], x) for x in DRUGS]
        for i, (name, extra) in enumerate(names):
            r = c.rng("rule", ikey, name)
            turn = r.choice(TURNAROUNDS)
            docs = ", ".join(r.sample(DOC_POOL, 3))
            bullets = []
            if kind == "procedures":
                code = _code(i)
                head = f"{name} (code {code})"
                crit = CRITERIA[extra].format(n=r.choice([3, 6]))
                ent = {"insurer": iname, "procedure": name, "code": code}
                for p in mine:
                    req = proc[p["slug"], name][0]
                    bullets.append((p, "required" if req else "not required"))
            else:
                head = _disp(extra)
                crit = ("a diagnosis that matches the labeled use, a record of the first-line drugs "
                        "tried and why they failed, and current labs where applicable")
                ent = {"insurer": iname, "drug": name}
                for p in mine:
                    tier, pa, _ = drug[p["slug"], name]
                    bullets.append((p, "not covered" if tier is None else
                                    "required" if pa else "not required"))
            lines = "\n".join(f"- {p['name']}: prior authorization {s}" for p, s in bullets)
            h = d.add(head, f"{iname} rules for {head}.\n\nCriteria: {crit}.\n\nRequired documents: "
                      f"{docs}.\n\nTurnaround time: {turn}.\n\nBy plan:\n{lines}")
            if kind == "procedures":
                for p, s in bullets:
                    c.fact("procedure_prior_auth", d, h, {**ent, "plan": p["name"]}, s,
                           f"{p['name']}: prior authorization {s}")
            c.fact("pa_turnaround", d, h, ent, turn, f"Turnaround time: {turn}")
            c.fact("pa_required_documents", d, h, ent, docs, f"Required documents: {docs}")


def _plan_docs(c, p):
    iname, phone, *_ = INSURERS[p["insurer"]]
    r = c.rng("benefit", p["slug"])
    lvl = p["level"]
    d = c.doc(f"benefits/{p['slug']}.md", "benefits_summary", f"{p['name']} benefits summary",
              insurer=p["insurer"], plan=p["slug"])
    d.add("Plan snapshot", f"{p['name']} is a {p['type']} plan from {iname}. It is designed for members "
          "who want predictable access to care. See the Evidence of Coverage for full terms.")
    vis = [50, 100, 150][lvl]
    h = d.add("Vision and dental", f"Annual vision exam allowance: ${vis}. Adult dental is limited to "
              "emergency care. Pediatric dental cleanings are covered twice a year.")
    c.fact("vision_allowance", d, h, {"insurer": iname, "plan": p["name"]}, f"${vis}",
           f"Annual vision exam allowance: ${vis}")
    days = r.choice([60, 90])
    h = d.add("Mail order pharmacy", f"Maintenance drugs can be filled through mail order. Maximum "
              f"mail order supply: {days} days. Mail order saves one copay per fill.")
    c.fact("mail_order_days", d, h, {"insurer": iname, "plan": p["name"]}, days,
           f"Maximum mail order supply: {days} days")
    d.add("Telehealth", "Video and phone visits with in-network providers are covered. Telehealth "
          "visits are not available for emergency symptoms.")
    d.add("Care management", "Members with diabetes, heart failure, asthma or COPD can enroll in a "
          "care management program with a nurse coach at no cost.")
    d.add("Contact us", f"Member services for {p['name']}: {phone}. Hours are Monday to Friday.")


def _appeals(c, ikey):
    iname, phone, _f, _p, days, hours, _pl = INSURERS[ikey]
    d = c.doc(f"appeals/{ikey}.md", "appeals_guide", f"{iname} appeals guide", insurer=ikey)
    h = d.add("Filing deadline", f"A member or provider can appeal a denial within {days} days of "
              "the denial letter. Late appeals need a written reason for the delay.")
    c.fact("appeal_deadline", d, h, {"insurer": iname}, f"{days} days", f"within {days} days")
    h = d.add("Expedited appeals", f"When delay could seriously harm the member, request an expedited "
              f"appeal. {iname} decides expedited appeals within {hours} hours.")
    c.fact("appeal_expedited_hours", d, h, {"insurer": iname}, f"{hours} hours", f"within {hours} hours")
    d.add("What to include", "Include the member ID, the denial reference number, the clinical "
          "reasons the service is needed, and any new records.")
    d.add("Levels of appeal", "The first level is an internal review by a different reviewer. The "
          "second level is a panel review. After that, members may request external review.")
    d.add("Contact", f"Send appeals through the provider portal or call {phone}.")


def _clinics(c, plans):
    for ci, (ckey, (cname, phone, fax)) in enumerate(CLINICS.items()):
        r = c.rng("clinic", ckey)
        ent = {"clinic": cname}
        faq = c.doc(f"clinics/{ckey}-faq.md", "clinic_faq", f"{cname} frequently asked questions",
                    clinic=ckey)
        wk = ["8:00 am to 5:00 pm", "7:30 am to 4:30 pm"][ci]
        sat = ["9:00 am to 1:00 pm", "closed"][ci]
        h = faq.add("Office hours", f"{cname} is open Monday to Friday {wk}. Saturday: {sat}. "
                    "The office is closed on Sundays and major holidays.")
        c.fact("clinic_hours", faq, h, {**ent, "days": "Monday to Friday"}, wk, f"Monday to Friday {wk}")
        c.fact("clinic_hours", faq, h, {**ent, "days": "Saturday"}, sat, f"Saturday: {sat}")
        faq.add("New patients", "New patients should arrive 20 minutes early with a photo ID and "
                "insurance card. Forms can be completed online before the visit.")
        h = faq.add("Phone and fax", f"Front desk: {phone}. Fax for records: {fax}. After-hours "
                    "calls reach a nurse triage line.")
        c.fact("clinic_phone", faq, h, ent, phone, f"Front desk: {phone}")
        faq.add("Telehealth", "Video visits are offered for follow-ups, medication reviews and minor "
                "illnesses. Book by phone or the patient portal.")
        faq.add("Parking and access", "Free parking is behind the building. The entrance is "
                "wheelchair accessible.")
        bill = c.doc(f"clinics/{ckey}-billing.md", "clinic_faq", f"{cname} billing and insurance",
                     clinic=ckey)
        bill.add("Billing questions", "Statements are mailed monthly. Payment plans are available on "
                 "request. Copays are collected at check-in.")
        accepted = [p for p in plans if r.random() < 0.65] or plans[:3]
        lines = "\n".join(f"- {p['name']}: {'accepted' if p in accepted else 'not accepted'}"
                          for p in plans)
        h = bill.add("Accepted insurance plans", f"{cname} participates with these plans.\n\n{lines}")
        for p in plans:
            s = "accepted" if p in accepted else "not accepted"
            c.fact("clinic_plan_accepted", bill, h, {**ent, "plan": p["name"]}, s, f"{p['name']}: {s}")
        bill.add("Self-pay patients", "Self-pay visits are discounted 20 percent when paid at check-in. "
                 "Ask the front desk for a good faith estimate.")
        ref = c.doc(f"clinics/{ckey}-refills-referrals.md", "clinic_faq",
                    f"{cname} refills and referrals", clinic=ckey)
        n = r.choice([2, 3, 5])
        h = ref.add("Refill policy", f"Refill requests take {n} business days. Request refills through "
                    "the pharmacy or the patient portal. Controlled substances cannot be refilled by phone.")
        c.fact("clinic_refill_days", ref, h, ent, f"{n} business days", f"Refill requests take {n} business days")
        lines = "\n".join(f"- {p['name']}: referral {'required' if p['type'] == 'HMO' else 'not required'}"
                          for p in plans)
        h = ref.add("Specialist referrals", f"Referral rules depend on the insurance plan.\n\n{lines}")
        for p in plans:
            s = "required" if p["type"] == "HMO" else "not required"
            c.fact("clinic_referral_required", ref, h, {**ent, "plan": p["name"]}, s,
                   f"{p['name']}: referral {s}")
        ref.add("Referral turnaround", "Referral requests are processed within 3 business days.")


def _patients(c, plans, drug, proc):
    ckeys = list(CLINICS)
    for i, name in enumerate(PATIENT_NAMES):
        r = c.rng("patient", i)
        pid = f"PT-9{i + 1:05d}"
        p = plans[i % len(plans)]
        cname = CLINICS[ckeys[i % 2]][0]
        mid = f"FAKE-{p['insurer'][:2].upper()}-{r.randint(100000, 999999)}"
        ent = {"patient": name, "patient_id": pid}
        meta = {"patient": pid, "insurer": p["insurer"], "plan": p["slug"], "clinic": ckeys[i % 2]}
        dob = f"19{r.randint(40, 99)}-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}"
        d = c.doc(f"patients/{pid}-intake.md", "patient_intake", f"Intake form for {name} ({pid})", **meta)
        d.add("Patient information", f"Name: {name}. Patient ID: {pid}. Date of birth: {dob}. This is a "
              "fabricated test record.")
        h = d.add("Insurance", f"Plan: {p['name']}. Member ID: {mid}.")
        c.fact("patient_plan", d, h, ent, p["name"], f"Plan: {p['name']}")
        c.fact("patient_member_id", d, h, ent, mid, f"Member ID: {mid}")
        h = d.add("Care team", f"Primary care clinic: {cname}.")
        c.fact("patient_clinic", d, h, ent, cname, f"Primary care clinic: {cname}")
        al = r.choice(ALLERGIES)
        h = d.add("Allergies", f"Allergies: {al}.")
        c.fact("patient_allergy", d, h, ent, al, f"Allergies: {al}")
        d.add("Emergency contact", f"Contact: {r.choice(PATIENT_NAMES)} (fabricated). Phone: 555-01"
              f"{r.randint(10, 99)}.")
        m = c.doc(f"patients/{pid}-medications.md", "patient_medications",
                  f"Medication list for {name} ({pid})", **meta)
        m.add("Overview", f"Current medications for {name}. Pharmacy: Fictional Pharmacy, 555-01"
              f"{r.randint(10, 99)}. Plan: {p['name']}.")
        for dr in r.sample(DRUGS, r.randint(3, 5)):
            refills = r.randint(0, 5)
            h = m.add(f"Medication: {dr[0]}", f"{_disp(dr)} for {dr[2]}. Dose: {dr[4]}. Refills "
                      f"remaining: {refills}.")
            e = {**ent, "drug": dr[0]}
            c.fact("patient_medication_dose", m, h, e, dr[4], f"Dose: {dr[4]}")
            c.fact("patient_refills_remaining", m, h, e, refills, f"Refills remaining: {refills}")
        needs = [(n, k) for (n, k) in PROCEDURES if proc[p["slug"], n][0]]
        pname, _cls = r.choice(needs)
        code = proc[p["slug"], pname][2]
        a = c.doc(f"patients/{pid}-prior-auth-request.md", "patient_prior_auth_request",
                  f"Prior authorization request for {name} ({pid})", **meta)
        a.add("Request summary", f"Patient: {name} ({pid}). Plan: {p['name']}. Member ID: {mid}. "
              f"Requesting clinic: {cname}.")
        h = a.add("Requested service", f"Service: {pname}. Procedure code: {code}.")
        c.fact("patient_pa_procedure", a, h, ent, f"{pname} ({code})", f"Procedure code: {code}")
        a.add("Clinical justification", f"The patient has symptoms that justify {pname}. Conservative "
              "treatment was tried without enough relief. Supporting notes are attached.")
        st = r.choice(["pending", "approved", "denied", "more information requested"])
        h = a.add("Status", f"Status: {st}. Submitted through the {INSURERS[p['insurer']][3]} portal.")
        c.fact("patient_pa_status", a, h, {**ent, "procedure": pname, "code": code}, st, f"Status: {st}")


def _pdf_bytes(d: Doc) -> bytes:
    pdf = FPDF()
    pdf.set_creation_date(datetime(2027, 1, 1))
    pdf.set_title(d.title)
    pdf.set_subject(json.dumps(d.meta, sort_keys=True))
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 8, d.title, new_x="LMARGIN", new_y="NEXT")
    for heading, body in d.sections:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 6, f"Section {heading}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, body, new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def _md_text(d: Doc) -> str:
    front = "\n".join(f"{k}: {v}" for k, v in d.meta.items())
    secs = "\n\n".join(f"## {h}\n\n{b}" for h, b in d.sections)
    return f"---\n{front}\n---\n\n# {d.title}\n\n{secs}\n"


def generate_corpus(out: str | Path = "data/corpus", seed: int = 7) -> dict:
    out = Path(out)
    for sub in ("policies", "benefits", "appeals", "prior_auth", "clinics", "patients"):
        shutil.rmtree(out / sub, ignore_errors=True)
    plans = list(_plans())
    c = Corpus(seed)
    drug, proc = _benefit_tables(c, plans)
    for p in plans:
        _policy(c, p, drug, proc)
        _plan_docs(c, p)
    for ikey in INSURERS:
        _rules(c, ikey, plans, drug, proc)
        _appeals(c, ikey)
    _clinics(c, plans)
    _patients(c, plans, drug, proc)
    for d in c.docs:
        f = out / d.path
        f.parent.mkdir(parents=True, exist_ok=True)
        if d.path.endswith(".pdf"):
            f.write_bytes(_pdf_bytes(d))
        else:
            f.write_text(_md_text(d), encoding="utf-8", newline="\n")
    with (out / "facts.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for fact in c.facts:
            fh.write(json.dumps(fact, sort_keys=True) + "\n")
    (out / "README.md").write_text(
        "# Synthetic corpus\n\nEverything in this directory is fabricated. The insurers, plans, "
        "clinics, patients, member IDs, phone numbers and procedure codes are invented. Drug names "
        "are real so that speech-to-text confusions can be measured, but all coverage rules, tiers "
        "and prices are made up.\n\nRegenerate with `uv run callrecall generate-corpus` "
        f"(seed {seed}). `facts.jsonl` lists every atomic fact with its source document and "
        "section.\n", encoding="utf-8", newline="\n")
    return {"documents": len(c.docs), "facts": len(c.facts)}
