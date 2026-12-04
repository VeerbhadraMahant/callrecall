# CallRecall conventions

- Python 3.12, uv only (`uv add`, `uv sync`, `uv run`); never pip. src layout, package `callrecall`.
- Runtime deps are all declared in pyproject.toml already; avoid touching uv.lock unless needed.
- Postgres (pgvector) runs via `docker compose up -d` on host port 5433 (5432 is a native
  Postgres; do not use it). Default URL is in `.env.example`.
- NEVER read, edit, or commit `.env`. No emojis anywhere (code, comments, docs, commits).
- All data is synthetic.

## Layout (add subpackages only when you have code for them)

- `src/callrecall/ingest`, `retrieval`, `memory`, `answer`, `eval`, `noise`, `demo`
- `src/callrecall/api/app.py` is the FastAPI app; `config.py` settings; `db.py` async pool.
- `src/callrecall/migrations/NNN_name.sql`: plain SQL, applied in filename order by
  `uv run callrecall migrate` (advisory-locked, sha256 recorded).
  `001_core.sql` exists; `002_memory.sql` is reserved for the memory store; `003_*` onward for
  everything else. Never edit an applied migration; add a new one.
- Each migration runs in one transaction, so no `create index concurrently`.
- Changing `DB_PORT` also requires changing `DATABASE_URL` and `CALLRECALL_TEST_ADMIN_URL`.

## Commands

- Test: `uv run pytest` (uses database `callrecall_test`, created automatically)
- Lint: `uv run ruff check .` (line length 100)
- Work on a feature branch; never push to the default branch.

## Retrieval and evals

- `/retrieve` caches results in-process: evals must call `search()` in-process or pass `cache=false`.

## Frozen tests

tests/contract/ and tests/test_frozen_contract.py are frozen by the project owner (enforced by the hook in .claude/ from git tag `contract-v1`). Never edit, delete, or rename them, never weaken the hook, and never delete or move the `contract-v1` tag. Add new tests in other files. If a frozen test blocks legitimate work, stop and ask the owner.
