# Per-patient memory: design note

Facts from earlier calls ("insurance_plan: Aetna PPO", "medication: metformin 500mg") are kept per
patient so the answer step can use them next to retrieved passages. Code: `callrecall.memory`,
routes: `callrecall.api.memory`, schema: `migrations/002_memory.sql`. All data is synthetic.

## Data model

One append-only table, `memory_entries`: `patient_id`, `key` (e.g. `allergy`), `value`, `source`
(call id or `manual`), `created_by`, `created_at`, optional `expires_at`, and the end of life:
`ended_at`, `end_kind` (`superseded` or `retracted`), `end_reason`, `ended_by`, `superseded_by`.
Values are never overwritten or deleted. An entry is active while `ended_at` is null and
`expires_at` is null or in the future. Check constraints tie the end fields together;
`superseded_by` is unique (an entry is superseded once) and a composite foreign key forces the
replacement to have the same patient and key. A partial index covers "active memory for patient X".

Single-valued keys (`SINGLE_VALUED_KEYS` in `memory/store.py`: insurance_plan, callback_preference,
preferred_pharmacy) supersede the current entry when a new value is remembered. Every other key
is multi-valued: several entries are active together and each is corrected or retracted alone.
Locking: every write (`remember`, `correct`, `retract`) first takes a transaction-scoped
advisory lock on (patient, key), then the row lock (`correct` and `retract` read the entry's key
first, take the key lock, then lock the row with `for update`). Writers for one patient and key
therefore run one at a time, so under READ COMMITTED a concurrent `remember` always sees the
result of a `correct`. As a backstop the database enforces it: a unique partial index on
(patient_id, key) where `ended_at` is null and key is single-valued allows at most one active
row, so at most one row is ever superseded. The index list must match `SINGLE_VALUED_KEYS`
(a test checks this). Because the index forbids two active rows even briefly, a replacement id
is reserved from the sequence, the old row is ended pointing at it, then the new row is inserted;
the `superseded_by` foreign key is deferred to commit. `context_block` collapses whitespace and
turns brackets in values and sources into parentheses so stored text cannot forge a citation.

## Correction and expiry

- `correct` inserts a new entry (same key) and marks the old one `superseded` with the reason
  and actor. Correcting or retracting an entry that has already ended is refused (HTTP 409).
- `retract` marks an entry wrong or no longer true, with a required reason; no replacement.
- Expiry is enforced on read: `active` filters on `expires_at`. Expired rows stay for history.
- `active(as_of=t)` replays the timeline: created by t, not yet ended at t, not expired at t.
  `history(key)` returns the whole chain, oldest first.

## Patient scoping

Every function and route takes `patient_id`, and an entry id is only ever looked up together
with it (`where id = ? and patient_id = ?`). Another patient's entry id gives "not found" (404),
indistinguishable from a missing id, so ids leak nothing. There is deliberately no all-patients
listing. This keeps one caller's memory from reaching another patient's answer.

## Citing entries

`context_block` renders active memory, one line each:
`[memory:12] insurance_plan: Aetna PPO (source call-7, recorded 2026-03-01)`. The answer step puts
this block next to the retrieved passages and cites `[memory:<id>]` like a passage; the id
resolves through `history` or the correction routes, which also show how a fact changed.

## Not done

- No LLM extraction of facts from transcripts; entries come from explicit calls.
- No encryption at rest and no authentication on the routes; `actor` is a caller-supplied label.
- No automatic review of expired entries and no conflict detection across keys.
- The single-valued key list is code and SQL; a new single-valued key needs a code change and a
  new migration for the index.
