# Phase 2 eval matrix: clean text, real ASR transcripts, and injected noise, against a database
# holding the ingested and embedded corpus (callrecall ingest; callrecall embed).
# Reproduce with: powershell -File scripts/phase2_matrix.ps1 [-Speak]
# The committed transcripts in data/eval/asr/ are used as-is. -Speak regenerates the Piper-only
# standalone transcripts (free); question_mixed.jsonl also used ElevenLabs (free-tier quota), so
# regenerating it gives different audio for its first 31 turns.
param([switch]$Speak)
$ErrorActionPreference = "Stop"
$db = if ($env:CALLRECALL_EVAL_DB) { $env:CALLRECALL_EVAL_DB } else {
    "postgresql://callrecall:callrecall@localhost:5433/callrecall_e2e" }
$sc = "data/eval/scenarios.jsonl"
$asr = "data/eval/asr"
$out = "reports/eval/phase2"
New-Item -ItemType Directory -Force $out | Out-Null

function Invoke-Eval([string]$name, [string[]]$extra) {
    Write-Host "== $name"
    uv run callrecall eval run --scenarios $sc --database-url $db --out "$out/$name.json" @extra
    if ($LASTEXITCODE -ne 0) { throw "eval run failed: $name" }
}

if ($Speak) {
    uv run callrecall noise speak --input $sc --turns --id-field turn_id --text-field standalone `
        --out "$asr/standalone_piper.jsonl" --engine piper --stt-model small.en
    uv run callrecall noise build-table --pairs "$asr/question_mixed.jsonl" `
        --out data/noise/confusions.json
}

# Clean text, every mode.
foreach ($f in "question", "standalone") {
    foreach ($m in "keyword", "dense", "hybrid", "rerank") {
        Invoke-Eval "clean-$f-$m" @("--mode", $m, "--field", $f)
    }
}
# Real ASR transcripts.
foreach ($m in "keyword", "dense", "hybrid", "rerank") {
    Invoke-Eval "asr-question-$m" @("--mode", $m, "--transcripts", "$asr/question_mixed.jsonl")
}
Invoke-Eval "asr-standalone-hybrid" @("--mode", "hybrid", "--transcripts",
    "$asr/standalone_piper.jsonl")
# Injected noise at fixed word error rates.
foreach ($f in "question", "standalone") {
    foreach ($w in "0.05", "0.10", "0.20", "0.30") {
        Invoke-Eval "noise$w-$f-hybrid" @("--mode", "hybrid", "--field", $f,
            "--noise-wer", $w, "--noise-seed", "1")
    }
}
# Cited answers from the local LLM (slow: about 2-4 s per turn; needs Ollama with qwen2.5:7b).
Invoke-Eval "answers-standalone-hybrid" @("--mode", "hybrid", "--field", "standalone", "--answers")
Invoke-Eval "answers-asr-question-hybrid" @("--mode", "hybrid", "--transcripts",
    "$asr/question_mixed.jsonl", "--answers")
uv run callrecall eval table "$out/*.json"
# Regression gate against the committed baseline (hybrid, standalone, clean).
uv run callrecall eval check --report "$out/clean-standalone-hybrid.json" `
    --baseline data/eval/baseline.json
