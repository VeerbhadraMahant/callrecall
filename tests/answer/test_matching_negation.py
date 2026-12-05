import pytest

from callrecall.answer.grounding import matches

LISTG = "medication history, imaging report, diagnosis code list"

CASES = [
    # over-credit probes: must be False
    ("PPO", "an HMO plan, not a PPO", False),
    ("PPO", "It is an HMO plan and is not a PPO. [1]", False),
    ("250 mg once daily", "250 mg twice daily", False),
    ("250 mg once daily", "Take 250 mg three times daily.", False),
    ("Tier 2", "Tier 3, previously Tier 2", False),
    ("Tier 2", "It is no longer Tier 2; it is Tier 3.", False),
    (LISTG, "It requires medication history and imaging report but not diagnosis code list.",
     False),
    # true-positive controls: must stay True
    ("Tier 2", "Tier 2, not Tier 3", True),
    ("Tier 2", "It is Tier 2 rather than Tier 3.", True),
    ("PPO", "It is a PPO plan, not an HMO.", True),
    ("250 mg once daily", "Take 250 mg once a day.", True),
    ("250 mg once daily", "250 mg once daily, not twice daily.", True),
    ("30 days", "The plan does not exceed 30 days of supply.", True),
    (LISTG, "It requires medication history, imaging report and diagnosis code list.", True),
]


@pytest.mark.parametrize("gold,text,want", CASES)
def test_negation_and_frequency(gold, text, want):
    assert matches(gold, text) is want


CASES2 = [
    ("$45", "The copay is not $25 but $45", True),
    ("$45", "The copay is $45, not $25", True),
    ("30 days", "Not more than 30 days", True),
    ("Tier 2", "It is not Tier 3 but Tier 2", True),
    ("Tier 2", "Tier 2 (not Tier 3)", True),
    ("Tier 2", "It is no longer Tier 3; it is now Tier 2", True),
    ("Tier 2", "Tier 3 now, formerly Tier 2", False),
    ("not required", "No, prior authorization is not required", True),
    ("250 mg twice daily", "250 mg every 12 hours", True),
    ("250 mg twice daily", "250 mg two times a day", True),
    ("250 mg twice daily", "250 mg", True),
    ("250 mg twice daily", "250 mg once daily", False),
    ("250 mg three times daily", "250 mg every 8 hours", True),
    ("250 mg three times daily", "250 mg three times a day", True),
    ("250 mg once daily", "250 mg every 24 hours", True),
    ("250 mg once daily", "250 mg one time a day", True),
    ("250 mg once daily", "250 mg every 12 hours", False),
    ("twice daily", "twice a day", True),
    ("twice daily", "once daily", False),
]


@pytest.mark.parametrize("gold,text,want", CASES2)
def test_fix_round_1(gold, text, want):
    assert matches(gold, text) is want
