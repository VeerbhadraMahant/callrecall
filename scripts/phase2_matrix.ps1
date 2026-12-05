# Phase 2 eval matrix: clean, real ASR transcripts, and injected noise, against the ingested
# e2e database. Reproduce with: powershell -File scripts/phase2_matrix.ps1
$ErrorActionPreference = "Stop"
$db = if ($env:CALLRECALL_EVAL_DB) { $env:CALLRECALL_EVAL_DB } else {
    "postgresql://callrecall:callrecall@localhost:5433/callrecall_e2e" }
$sc = "data/eval/scenarios.jsonl"
$out = "reports/eval/phase2"
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-Eval([string]$name, [string[]]$extra) {
    Write-Host "== $name"
    uv run callrecall eval run --scenarios $sc --database-url $db --out "$out/$name.json" @extra
    if ($LASTEXITCODE -ne 0) { throw "eval run failed: $name" }
}

# 1. Spoken standalone questions with Piper only (free), for ASR without follow-up pronouns.
uv run callrecall noise speak --input $sc --turns --id-field turn_id --text-field standalone `
    --out data/generated/asr/standalone_piper.jsonl --engine piper --stt-model small.en
# 2. Confusion table from every real (reference, transcript) pair.
uv run callrecall noise build-table --pairs data/generated/asr/question_mixed.jsonl `
    --out data/noise/confusions.json

# 3. Clean text, every mode.
foreach ($f in "question", "standalone") {
    foreach ($m in "keyword", "dense", "hybrid", "rerank") {
        Invoke-Eval "clean-$f-$m" @("--mode", $m, "--field", $f)
    }
}
# 4. Real ASR transcripts.
foreach ($m in "keyword", "dense", "hybrid", "rerank") {
    Invoke-Eval "asr-question-$m" @("--mode", $m, "--transcripts",
        "data/generated/asr/question_mixed.jsonl")
}
Invoke-Eval "asr-standalone-hybrid" @("--mode", "hybrid", "--transcripts",
    "data/generated/asr/standalone_piper.jsonl")
# 5. Injected noise at fixed word error rates.
foreach ($f in "question", "standalone") {
    foreach ($w in "0.05", "0.10", "0.20", "0.30") {
        Invoke-Eval "noise$w-$f-hybrid" @("--mode", "hybrid", "--field", $f,
            "--noise-wer", $w, "--noise-seed", "1")
    }
}
uv run callrecall eval table "$out/*.json"
