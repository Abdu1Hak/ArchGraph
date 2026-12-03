# Run benchmark v2 repeats back to back in the background, 5 key-shards each, resumable.
#   .\scripts\benchmark\v2\repeats.ps1 -Tags ct_r2,ct_r3                       # frozen config of ct_r1 (F1-F4)
#   .\scripts\benchmark\v2\repeats.ps1 -Profile v3 -Tags v3_r1,v3_r2,v3_r3      # + F9-F11, with control + oracle
# Re-running resumes unfinished shards. After each tag, answers are judged (judge.py, gemini-3.1-flash-lite).
# Quota (free tier, gemini-3.5-flash-lite, per key): 15 RPM (governed at 13) and 500 RPD. One v3 repeat of the
# 50-question chain-test costs about 105 retrieval/generation requests per key; HippoRAG 2 is not rerun in v3
# (none of its components changed; compare against ct_r1..ct_r3).
param([string[]]$Tags = @("ct_r2", "ct_r3"), [string]$Set = "chain_test.json", [string]$Profile = "frozen",
      [string]$StartAt = "")
if ($StartAt) {   # wait for the daily quota reset, e.g. -StartAt "03:20"
    $at = [datetime]::Parse($StartAt); if ($at -lt (Get-Date)) { $at = $at.AddDays(1) }
    Start-Sleep -Seconds ([int]($at - (Get-Date)).TotalSeconds)
}
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$env:PYTHONPATH = $root
$py = Join-Path $root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "data/benchmark/v2/logs" | Out-Null
$base = @("--set", $Set, "--unified", "--raw-question", "--candidate-k", 20, "--vector-k", 6, "--graph-k", 8, "--answer-prompt", "v2")
if ($Profile -eq "v3") {
    $cfg = $base + @("--rerank-depth", 40, "--rerank-chars", 2000, "--rerank-prompt", "v2", "--pool", "--expand",
                     "--systems", "S4_ARCHGRAPH", "S1_HYBRID")
} else {
    $cfg = $base + @("--rerank-depth", 30, "--rerank-chars", 700)
}
foreach ($tag in $Tags) {
    $procs = @()
    foreach ($i in 0..4) {
        # Resume a shard after transient crashes (e.g. 503 overload), at most 5 times; stop on daily quota.
        $args1 = (@("-m", "scripts.benchmark.v2.run", "--key-index", $i, "--of", 5, "--tag", $tag) + $cfg) -join " "
        $log = "data/benchmark/v2/logs/${tag}_k$i.log"
        $loop = "Set-Location '$root'; `$env:PYTHONPATH='$root'; for (`$n=0; `$n -lt 5; `$n++) { & '$py' $args1 *>> $log; " +
                "if (`$LASTEXITCODE -eq 0 -or (Select-String -Path $log -Pattern 'daily quota exhausted' -Quiet)) { break }; Start-Sleep 30 }"
        $procs += Start-Process -FilePath "powershell" -ArgumentList @("-NoProfile", "-Command", $loop) -WindowStyle Hidden -PassThru
        Start-Sleep -Seconds 18      # staggered: simultaneous starts deadlock Postgres' schema check
    }
    $procs | Wait-Process
    $procs = @()
    foreach ($i in 0..4) {
        $a = @("-m", "scripts.benchmark.v2.judge", "--tags", $tag, "--set", $Set, "--key-index", $i, "--of", 5)
        $procs += Start-Process -FilePath $py -ArgumentList $a -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput "data/benchmark/v2/logs/judge_${tag}_k$i.log" -RedirectStandardError "data/benchmark/v2/logs/judge_${tag}_k$i.err"
    }
    $procs | Wait-Process
    Add-Content "update.md" "[$(Get-Date -Format 'HH:mm')] repeats driver: $tag finished and judged"
    if ($Profile -eq "v3") {
        $done = @($Tags[0..([array]::IndexOf($Tags, $tag))])
        & $py -m scripts.benchmark.v2.report_repeats --set $Set --tags @done --borrow "S2_HIPPORAG2=ct_r1,ct_r2,ct_r3" *> "data/benchmark/v2/analysis/v3_report.txt"
    }
}
