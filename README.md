# CallRecall

A retrieval (RAG) and per-patient memory layer for a healthcare phone agent, plus an eval
harness that measures how speech-to-text errors degrade retrieval and which fixes recover it.
Everything runs free and locally (Postgres + pgvector, local models).

Limitation: synthetic data, so absolute numbers will look better than on real clinic data.

## Quickstart

```
docker compose up -d
uv sync
uv run callrecall migrate
uv run pytest
uv run callrecall serve
```

Use `callrecall serve` rather than plain `uvicorn`: psycopg async needs a selector event loop, which
uvicorn does not pick on Windows. Set `CALLRECALL_TEST_DB` to give each parallel worktree its own
test database.

## Evaluation (Phase 2)

Measured results, including what failed: [docs/phase2-results.md](docs/phase2-results.md).

```
uv run callrecall ingest; uv run callrecall embed      # corpus into the database
uv run callrecall eval run --mode hybrid --field standalone --out reports/eval/run.json
uv run callrecall eval check --report reports/eval/run.json --baseline data/eval/baseline.json
powershell -File scripts/phase2_matrix.ps1             # the full matrix (needs Ollama for answers)
```
