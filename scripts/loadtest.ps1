# Load-test sweep for POST /retrieve: nginx -> N api replicas (Linux containers) -> existing db.
# Requires the repo's `db` service up (docker compose up -d) with database callrecall_e2e ingested.
# Example: powershell -File scripts/loadtest.ps1 -Replicas 1,2 -Rates 50,200 -Duration 20s
# Results: reports/loadtest/*.json (one per run, plus env info). Tears down only its own stack;
# it never touches the db container or the pgdata volume.
param(
    [string[]]$Replicas = @(1, 2),   # also accepts "1,2" under powershell -File
    [string[]]$Rates = @(50, 200),
    [string[]]$Scenarios = @("cached", "uncached"),
    [string[]]$Pipeline = @("true"),   # SEARCH_PIPELINE values to sweep: true, false
    [string]$Duration = "20s",
    [int]$PoolMax = 12,                # per-replica DB pool; replicas x PoolMax must fit max_connections
    [switch]$KeepUp,
    [switch]$Rebuild
)
$ErrorActionPreference = "Stop"
$Replicas = @($Replicas -split "," | ForEach-Object { [int]$_ })
$Rates = @($Rates -split "," | ForEach-Object { [int]$_ })
$Pipeline = @($Pipeline -split ",")
$Scenarios = @($Scenarios -split ",")
Set-Location (Split-Path $PSScriptRoot -Parent)
$compose = @("compose", "-f", "docker-compose.loadtest.yml")
$out = "reports/loadtest"
New-Item -ItemType Directory -Force $out | Out-Null
if (-not $env:HF_CACHE) { $env:HF_CACHE = (Join-Path $env:USERPROFILE ".cache/huggingface") -replace '\\', '/' }
$env:POOL_MAX = $PoolMax

$maxConn = [int](docker exec callrecall-db-1 psql -U callrecall -tAc "show max_connections")
$biggest = ($Replicas | Measure-Object -Maximum).Maximum
if ($biggest * $PoolMax -gt $maxConn - 10) {
    throw "$biggest replicas x pool $PoolMax exceeds Postgres max_connections $maxConn (10 reserved)"
}

$gpu = if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    (nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader) -join "; "
} else { "nvidia-smi not found" }
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
$ollama = [bool](Get-Process -Name "ollama*" -ErrorAction SilentlyContinue)

function Wait-Ready([int]$n) {
    # health first, then fire requests through nginx until every one returns 200 (models loaded)
    $body = '{"query":"warmup","k":5,"cache":false}'
    for ($i = 0; $i -lt 90; $i++) {
        $ok = $true
        try {
            1..($n * 4) | ForEach-Object {
                Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8080/retrieve -Body $body `
                    -ContentType "application/json" -TimeoutSec 10 | Out-Null
            }
        } catch { $ok = $false }
        if ($ok) { return }
        Start-Sleep -Seconds 2
    }
    throw "stack did not become ready"
}

# build only when the image is missing (the CUDA torch layers make a build slow); -Rebuild forces it
$build = @()
if ($Rebuild -or -not (docker images -q callrecall-api:loadtest)) { $build = @("--build") }
try {
    foreach ($pipe in $Pipeline) {
        foreach ($n in $Replicas) {
            $env:SEARCH_PIPELINE = $pipe
            Write-Host "== replicas=$n pipeline=$pipe"
            docker @compose up -d $build --force-recreate --scale api=$n api nginx
            if ($LASTEXITCODE -ne 0) { throw "compose up failed" }
            Wait-Ready $n
            $cuda = (docker @compose exec -T --index=1 api python -c "import torch;print(torch.cuda.is_available())").Trim()
            foreach ($sc in $Scenarios) {
                foreach ($rate in $Rates) {
                    $name = "r${n}_${sc}_${rate}_pipe-${pipe}"
                    $env:REPLICAS = $n; $env:SCENARIO = $sc; $env:RATE = $rate; $env:DURATION = $Duration
                    $env:OUT = "/out/$name.json"
                    docker @compose --profile k6 run --rm k6
                    if ($LASTEXITCODE -ne 0) { Write-Warning "k6 exited $LASTEXITCODE for $name" }
                    $f = "$out/$name.json"
                    if (Test-Path $f) {
                        $j = Get-Content $f -Raw | ConvertFrom-Json
                        $extra = [ordered]@{ replicas = $n; pipeline = ($pipe -eq "true"); pool_max = $PoolMax
                            gpu = $gpu; cpu = $cpu; cuda_in_container = ($cuda -eq "True")
                            ollama_running = $ollama; db_max_connections = $maxConn }
                        foreach ($k in $extra.Keys) { $j | Add-Member -NotePropertyName $k -NotePropertyValue $extra[$k] }
                        $j | ConvertTo-Json | Set-Content $f -Encoding utf8
                    }
                }
            }
        }
    }
}
finally {
    if (-not $KeepUp) { docker @compose down }   # own project only; db and pgdata are untouched
}
