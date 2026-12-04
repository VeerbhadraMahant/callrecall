-- Per-patient memory. Append-only: a correction inserts a new row and marks the old one ended;
-- values are never overwritten or deleted. An entry is active while ended_at is null and
-- expires_at (if any) is in the future.
create table memory_entries (
    id bigint generated always as identity primary key,
    patient_id text not null check (patient_id <> ''),
    key text not null check (key ~ '^[a-z][a-z0-9_]{0,63}$'),
    value text not null check (value <> ''),
    source text not null check (source <> ''),   -- call id or 'manual'
    created_by text not null default 'system',
    created_at timestamptz not null default now(),
    expires_at timestamptz,
    ended_at timestamptz,
    end_kind text check (end_kind in ('superseded', 'retracted')),
    end_reason text,
    ended_by text,
    superseded_by bigint unique,                  -- unique: an entry is superseded at most once
    check (expires_at is null or expires_at > created_at),
    check ((ended_at is null) = (end_kind is null)),
    check ((end_kind = 'superseded') = (superseded_by is not null)),
    check (end_kind is null or ended_at >= created_at),
    check (superseded_by is null or superseded_by <> id),
    unique (id, patient_id, key),
    -- the replacement must belong to the same patient and key
    foreign key (superseded_by, patient_id, key) references memory_entries (id, patient_id, key)
        deferrable initially deferred   -- the replacement id is reserved before it is inserted
);

create index memory_entries_active_idx on memory_entries (patient_id, key) where ended_at is null;
create index memory_entries_history_idx on memory_entries (patient_id, key, created_at, id);

-- At most one active row for a single-valued key. Keep this list in sync with
-- SINGLE_VALUED_KEYS in memory/store.py (a test checks they match).
create unique index memory_entries_single_active_idx on memory_entries (patient_id, key)
    where ended_at is null
    and key in ('callback_preference', 'insurance_plan', 'preferred_pharmacy');
