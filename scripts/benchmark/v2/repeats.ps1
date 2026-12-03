# Run benchmark v2 repeats back to back in the background, 5 key-shards each, resumable.
#   .\scripts\benchmark\v2\repeats.ps1 -Tags ct_r2,ct_r3
# Same frozen configuration as ct_r1. Re-running resumes unfinished shards.
param([string[]]$Tags = @("ct_r2", "ct_r3"), [string]$Set = "chain_test.json")
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$env:PYTHONPATH = $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$cfg = @("--set", $Set, "--unified", "--raw-question", "--rerank-depth", 30, "--rerank-chars", 700,
         "--candidate-k", 20, "--vector-k", 6, "--graph-k", 8, "--answer-prompt", "v2")
foreach ($tag in $Tags) {
    $procs = @()
    foreach ($i in 0..4) {
        $a = @("-m", "scripts.benchmark.v2.run", "--key-index", $i, "--of", 5, "--tag", $tag) + $cfg
        $procs += Start-Process -FilePath $py -ArgumentList $a -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "data/benchmark/v2/logs/${tag}_k$i.log" -RedirectStandardError "data/benchmark/v2/logs/${tag}_k$i.err"
        Start-Sleep -Seconds 18      # staggered: simultaneous starts deadlock Postgres' schema check
    }
    $procs | Wait-Process
    Add-Content "update.md" "[$(Get-Date -Format 'HH:mm')] repeats driver: $tag finished (all shard processes exited)"
}
