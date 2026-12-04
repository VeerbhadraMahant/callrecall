# Synthetic corpus

Everything in this directory is fabricated. The insurers, plans, clinics, patients, member IDs, phone numbers and procedure codes are invented. Drug names are real so that speech-to-text confusions can be measured, but all coverage rules, tiers and prices are made up.

Regenerate with `uv run callrecall generate-corpus` (seed 7). `facts.jsonl` lists every atomic fact with its source document and section.
