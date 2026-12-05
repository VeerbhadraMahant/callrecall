import pytest

from callrecall.answer.grounding import matches

CASES = [
    # word order / extra words
    ("$45 copay", "The primary care visit copay on the plan is $45. [1]", True),
    ("$350 copay", "The ER copay is $350, waived if you are admitted [2]", True),
    ("40% coinsurance after deductible",
     "The cost is 40% coinsurance after the deductible. [1]", True),
    ("$0 copay as a preventive benefit", "It is covered at $0 [1].", True),
    # words in between
    ("250 mg once daily", "You are taking 250 mg of Lamisil once daily. [1]", True),
    ("more information requested", "The status is more information is requested [1].", True),
    ("1 package per 28 days", "Limited to 1 package every 28 days.", True),
    ("2 business days", "Approval takes two days.", True),
    # lists
    ("medication history, imaging report, diagnosis code list",
     "It requires medication history, imaging report, and diagnosis code list [1].", True),
    ("medication history, imaging report",
     "It requires medication history and a diagnosis code list.", False),
    # polarity golds
    ("accepted", "Yes, Stonegate Internal Medicine accepts Northbridge Health Silver PPO. [1]",
     True),
    ("accepted", "Stonegate Internal Medicine accepts that plan.", True),
    ("accepted", "Stonegate Internal Medicine does not accept that plan.", False),
    ("accepted", "That plan is out of network at Stonegate.", False),
    ("not accepted", "Stonegate does not accept that plan.", True),
    ("required", "Yes, that procedure needs prior authorization [1].", True),
    ("required", "No prior authorization is needed.", False),
    ("not required", "No referral is required for that clinic [1].", True),
    ("not required", "A referral is not required.", True),
    ("not required", "Yes, a referral is required.", False),
    # optional parenthetical codes
    ("PET scan for cancer staging (03985)", "It is a PET scan for cancer staging [2].", True),
    ("PET scan for cancer staging (03985)", "It is a PET scan for bone density.", False),
    # numbers need the same unit and exact value
    ("$45", "Your copay is $450.", False),
    ("$45", "Your copay is $45.", True),
    ("$45 copay", "The coinsurance is 45%.", False),
    ("250 mg once daily", "Take 25 mg once daily.", False),
    ("60 days", "The deadline is 60 hours.", False),
    ("Tier 2", "It is on tier two [1].", True),
    ("Tier 2", "It is on Tier 3.", False),
    # words rule
    ("closed", "The clinic is closed on Sundays.", True),
    ("the CedarDesk provider portal", "Submit it through the CedarDesk portal [1].", True),
    ("penicillin", "The patient is allergic to sulfa drugs.", False),
    ("8:00 am to 5:00 pm", "Open from 8 am to 5 pm.", True),
]


@pytest.mark.parametrize("gold,text,expected", CASES)
def test_matches(gold, text, expected):
    assert matches(gold, text) is expected


@pytest.mark.parametrize("gold,chunk,expected", [
    ("accepted", "Stonegate Internal Medicine. Plan status: accepted", True),
    ("not required", "Referral required: not required", True),
    ("$45 copay", "Primary care copay: $45 per visit. Specialist copay: $90", True),
    ("$45 copay", "Primary care copay: $450 per visit.", False),
])
def test_chunk_rules(gold, chunk, expected):
    assert matches(gold, chunk, chunk=True) is expected
